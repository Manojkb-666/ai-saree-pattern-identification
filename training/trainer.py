"""
Trainer Pipeline for Saree Design Recognition.
Manages training and validation loops, gradient clipping, learning rate scheduling,
memory monitoring, and reproducible checkpointing.
"""

import os
import time
import math
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config.schema import AppConfig
from models.registry import build_model
from losses.combined import CombinedSareeLoss
from training.scheduler import LinearWarmupCosineAnnealingLR
from training.checkpoint import save_checkpoint, load_checkpoint
from training.reproducibility import set_seed, seed_worker, get_environment_manifest
from training.memory_tracker import MemoryTracker
from data.dataset import SareeDataset
from data.sampling import PKBatchSampler

class SareeTrainer:
    def __init__(
        self,
        config: AppConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: Optional[torch.device] = None
    ):
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader

        # 1. Device selection
        if device is not None:
            self.device = device
        else:
            self.device = torch.device(
                "mps" if (config.device == "mps" and torch.backends.mps.is_available()) else "cpu"
            )

        print(f"Initializing Trainer on device: {self.device}")

        # 2. Seed and reproducibility
        set_seed(config.seed, deterministic=True)
        self.env_manifest = get_environment_manifest()

        # 3. Model construction
        num_classes = len(train_loader.dataset.class_to_idx)
        self.model = build_model(config, num_classes=num_classes).to(self.device)

        # 4. Loss function
        self.loss_fn = CombinedSareeLoss.from_config(config, num_classes=num_classes).to(self.device)

        # 5. Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay
        )

        # 6. Learning Rate Scheduler
        self.scheduler = LinearWarmupCosineAnnealingLR(
            optimizer=self.optimizer,
            warmup_epochs=config.training.lr_warmup_epochs,
            total_epochs=config.training.epochs,
            lr_min=config.training.lr_min,
            warmup_start_lr=config.training.lr_min
        )

        # 7. Utilities & State
        self.memory_tracker = MemoryTracker(self.device)
        self.checkpoint_dir = Path(config.training.checkpoint_dir).resolve()
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.history: List[Dict[str, Any]] = []

    def resume(self, checkpoint_path: str) -> Dict[str, Any]:
        """
        Resumes model, optimizer, scheduler, RNG, and training state from checkpoint.
        """
        ckpt_meta = load_checkpoint(
            path=checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            device=self.device,
            restore_rng=True
        )
        self.current_epoch = ckpt_meta["epoch"] + 1
        self.global_step = ckpt_meta["global_step"]
        self.best_val_loss = ckpt_meta.get("best_val_loss", float("inf"))
        print(
            f"Successfully resumed from {checkpoint_path}: "
            f"next epoch {self.current_epoch + 1}, global step {self.global_step}, "
            f"best val loss {self.best_val_loss:.4f}"
        )
        return ckpt_meta

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        epoch_losses = []
        comp_losses = {
            "supcon": [],
            "triplet": [],
            "consistency": [],
            "classification": [],
            "color_hn": []
        }
        grad_norms_before = []
        grad_norms_after = []
        non_finite_steps = 0

        # Update sampler epoch if applicable
        if hasattr(self.train_loader.batch_sampler, "set_epoch"):
            self.train_loader.batch_sampler.set_epoch(self.current_epoch)

        for batch_idx, batch in enumerate(self.train_loader):
            rgb = batch["rgb"].to(self.device, non_blocking=True)
            gray = batch["gray"].to(self.device, non_blocking=True)
            design_labels = batch["design_label"].to(self.device, non_blocking=True)
            class_targets = batch["class_label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            # Forward pass
            out = self.model(rgb=rgb, gray=gray)

            # Compute combined loss
            loss, breakdown = self.loss_fn(
                model_output=out,
                design_labels=design_labels,
                class_targets=class_targets,
                images=rgb
            )

            if not torch.isfinite(loss):
                print(f"Warning: Non-finite loss encountered at step {self.global_step}: {loss.item()}. Skipping step.")
                non_finite_steps += 1
                continue

            # Backward pass
            loss.backward()

            # Measure gradient norm before clipping
            grad_norm_pre = nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=float("inf")
            ).item()
            grad_norms_before.append(grad_norm_pre)

            # Apply gradient clipping (max norm = 1.0)
            nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.config.training.gradient_clip_norm
            )

            # Measure gradient norm post clipping
            grad_norm_post = torch.norm(
                torch.stack([torch.norm(p.grad.detach(), 2) for p in self.model.parameters() if p.grad is not None]),
                2
            ).item()
            grad_norms_after.append(grad_norm_post)

            # Optimizer step
            self.optimizer.step()
            self.global_step += 1

            if self.device.type == "mps":
                torch.mps.empty_cache()

            epoch_losses.append(loss.item())
            comp_losses["supcon"].append(breakdown["loss_supcon"])
            comp_losses["triplet"].append(breakdown["loss_triplet"])
            comp_losses["consistency"].append(breakdown["loss_consistency"])
            comp_losses["classification"].append(breakdown["loss_classification"])
            comp_losses["color_hn"].append(breakdown["loss_color_hn"])

        current_lr = self.optimizer.param_groups[0]["lr"]

        return {
            "train_loss": float(np.mean(epoch_losses)) if epoch_losses else float("nan"),
            "train_supcon": float(np.mean(comp_losses["supcon"])) if comp_losses["supcon"] else 0.0,
            "train_triplet": float(np.mean(comp_losses["triplet"])) if comp_losses["triplet"] else 0.0,
            "train_consistency": float(np.mean(comp_losses["consistency"])) if comp_losses["consistency"] else 0.0,
            "train_classification": float(np.mean(comp_losses["classification"])) if comp_losses["classification"] else 0.0,
            "train_color_hn": float(np.mean(comp_losses["color_hn"])) if comp_losses["color_hn"] else 0.0,
            "learning_rate": current_lr,
            "grad_norm_before_clip": float(np.mean(grad_norms_before)) if grad_norms_before else 0.0,
            "grad_norm_after_clip": float(np.mean(grad_norms_after)) if grad_norms_after else 0.0,
            "non_finite_steps": non_finite_steps
        }

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        self.model.eval()
        val_losses = []
        comp_losses = {
            "supcon": [],
            "triplet": [],
            "consistency": [],
            "hardest_pos": [],
            "hardest_neg": [],
            "active_violations": [],
            "valid_anchors": [],
            "total_anchors": []
        }

        for batch in self.val_loader:
            rgb = batch["rgb"].to(self.device, non_blocking=True)
            gray = batch["gray"].to(self.device, non_blocking=True)
            design_labels = batch["design_label"].to(self.device, non_blocking=True)

            out = self.model(rgb=rgb, gray=gray)
            loss, breakdown = self.loss_fn.forward_validation(
                model_output=out,
                design_labels=design_labels
            )

            if torch.isfinite(loss):
                val_losses.append(loss.item())
                comp_losses["supcon"].append(breakdown["loss_supcon"])
                comp_losses["triplet"].append(breakdown["loss_triplet"])
                comp_losses["consistency"].append(breakdown["loss_consistency"])
                comp_losses["hardest_pos"].append(breakdown["hardest_pos_dist"])
                comp_losses["hardest_neg"].append(breakdown["hardest_neg_dist"])
                comp_losses["active_violations"].append(breakdown["active_violations"])
                comp_losses["valid_anchors"].append(breakdown["valid_anchors"])
                comp_losses["total_anchors"].append(breakdown["total_anchors"])

            if self.device.type == "mps":
                torch.mps.empty_cache()

        mean_val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        mean_supcon = float(np.mean(comp_losses["supcon"])) if comp_losses["supcon"] else 0.0
        mean_triplet = float(np.mean(comp_losses["triplet"])) if comp_losses["triplet"] else 0.0
        mean_consistency = float(np.mean(comp_losses["consistency"])) if comp_losses["consistency"] else 0.0

        return {
            "val_loss": round(mean_val_loss, 4),
            "val_supcon": round(mean_supcon, 4),
            "val_triplet": round(mean_triplet, 4),
            "val_consistency": round(mean_consistency, 4),
            "val_hardest_pos_dist": round(float(np.mean(comp_losses["hardest_pos"])), 4) if comp_losses["hardest_pos"] else 0.0,
            "val_hardest_neg_dist": round(float(np.mean(comp_losses["hardest_neg"])), 4) if comp_losses["hardest_neg"] else 0.0,
            "val_active_violations": int(np.sum(comp_losses["active_violations"])) if comp_losses["active_violations"] else 0,
            "val_valid_anchors": int(np.sum(comp_losses["valid_anchors"])) if comp_losses["valid_anchors"] else 0,
            "val_total_anchors": int(np.sum(comp_losses["total_anchors"])) if comp_losses["total_anchors"] else 0,
            "val_excluded_components": ["auxiliary_classification", "color_hard_negative_mining"]
        }

    def fit(self, num_epochs: Optional[int] = None) -> List[Dict[str, Any]]:
        epochs = num_epochs if num_epochs is not None else self.config.training.epochs
        start_epoch = self.current_epoch
        print(f"\n--- Starting Training: Epochs {start_epoch + 1} to {epochs} ---")

        for epoch in range(start_epoch, epochs):
            self.current_epoch = epoch
            start_time = time.time()

            train_metrics = self.train_epoch()
            val_metrics = self.evaluate()
            
            # Step scheduler per epoch
            self.scheduler.step()

            epoch_time = time.time() - start_time
            val_loss = val_metrics["val_loss"]

            # Checkpoint management
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                save_checkpoint(
                    path=str(self.checkpoint_dir / "best_checkpoint.pt"),
                    epoch=epoch,
                    global_step=self.global_step,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    val_loss=val_loss,
                    best_val_loss=self.best_val_loss,
                    config=self.config.model_dump()
                )

            # Always save latest checkpoint
            save_checkpoint(
                path=str(self.checkpoint_dir / "latest_checkpoint.pt"),
                epoch=epoch,
                global_step=self.global_step,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                val_loss=val_loss,
                best_val_loss=self.best_val_loss,
                config=self.config.model_dump()
            )

            # Save periodic checkpoints
            if (epoch + 1) % self.config.training.save_every_epochs == 0:
                save_checkpoint(
                    path=str(self.checkpoint_dir / f"checkpoint_epoch_{epoch + 1}.pt"),
                    epoch=epoch,
                    global_step=self.global_step,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    val_loss=val_loss,
                    best_val_loss=self.best_val_loss,
                    config=self.config.model_dump()
                )

            epoch_record = {
                "epoch": epoch + 1,
                "epoch_time_s": round(epoch_time, 2),
                **train_metrics,
                **val_metrics,
                "is_best": is_best
            }
            self.history.append(epoch_record)

            print(
                f"Epoch [{epoch + 1:2d}/{epochs:2d}] "
                f"Train Loss: {train_metrics['train_loss']:.4f} | "
                f"Val Loss: {val_metrics['val_loss']:.4f} | "
                f"LR: {train_metrics['learning_rate']:.2e} | "
                f"Grad Norm: {train_metrics['grad_norm_after_clip']:.3f} | "
                f"Time: {epoch_time:.2f}s "
                f"{'*Best*' if is_best else ''}"
            )

        return self.history
