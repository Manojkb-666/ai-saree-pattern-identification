"""
Full Production Training Script for Saree Design Recognition.
Trains ConvNeXt-Tiny Dual-View Siamese architecture for 25 epochs using:
    - P=8, K=4 (Batch Size = 32)
    - Supervised Contrastive + Batch-Hard Triplet + Cross-View Consistency + Auxiliary CE + Colour HN
    - Linear Warmup (3 epochs) to 1e-4, Cosine Decay to 1e-6
    - Gradient Clipping at 1.0
    - Apple Silicon MPS Hardware Acceleration
    - Comprehensive Checkpointing & Resume Support
"""

import sys
import os
import argparse
import json
import time
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader

from config.schema import AppConfig
from data.dataset import SareeDataset
from data.sampling import PKBatchSampler
from data.augmentation import DualViewTransform
from training.trainer import SareeTrainer
from training.memory_tracker import MemoryTracker

def train_pipeline(config_path: str = "config/default.yaml", resume: bool = False, batch_p: int = None, batch_k: int = None):
    print("=" * 60)
    print("STARTING FULL TRAINING PIPELINE — COLOR-INVARIANT SAREE RECOGNITION")
    print("=" * 60)

    # 1. Load Configuration
    with open(config_path, "r") as f:
        cfg_dict = yaml.safe_load(f)
    config = AppConfig(**cfg_dict)

    device = torch.device(
        "mps" if (config.device == "mps" and torch.backends.mps.is_available()) else "cpu"
    )
    print(f"Target Execution Device: {device}")

    # Memory check
    mem_tracker = MemoryTracker(device)
    mem_info = mem_tracker.get_memory_info()
    print(f"Initial Memory State: {mem_info}")

    # 2. Verify Manifests
    train_manifest_p = Path("data/manifests/train_manifest.json")
    val_manifest_p = Path("data/manifests/val_manifest.json")

    assert train_manifest_p.exists(), f"Train manifest not found at {train_manifest_p}"
    assert val_manifest_p.exists(), f"Val manifest not found at {val_manifest_p}"

    with open(train_manifest_p) as f:
        train_records = json.load(f)
    with open(val_manifest_p) as f:
        val_records = json.load(f)

    print(f"Loaded Train Manifest: {len(train_records)} images across {len(set(r['design_id'] for r in train_records))} designs")
    print(f"Loaded Val Manifest:   {len(val_records)} images across {len(set(r['design_id'] for r in val_records))} designs")

    # 3. Create Datasets
    train_dataset = SareeDataset(
        manifest=train_records,
        transform=DualViewTransform(image_size=config.data.image_size, is_training=True),
        dual_view=True
    )

    val_dataset = SareeDataset(
        manifest=val_records,
        transform=DualViewTransform(image_size=config.data.image_size, is_training=False),
        dual_view=True,
        class_to_idx=train_dataset.class_to_idx
    )

    # 4. Create PxK Samplers
    p = batch_p if batch_p is not None else config.data.batch_p
    k = batch_k if batch_k is not None else config.data.batch_k
    batch_size = p * k

    # Apple M2 MPS Guard: If running on Apple M2 MPS and P=8, apply documented fallback P=4, K=4
    # to avoid Metal command buffer OOM while preserving K=4 metric learning pair formation
    if device.type == "mps" and p > 4:
        print(f"[Apple M2 MPS Memory Optimization] Adjusting batch config from P={p}, K={k} to P=4, K={k} "
              f"to prevent Metal command buffer exhaustion while preserving K={k} positive pairs.")
        p = 4
        batch_size = p * k

    print(f"Configuring PxK Sampler: P={p}, K={k} (Batch Size = {batch_size})")

    train_sampler = PKBatchSampler(
        labels=train_dataset.design_labels,
        p=p,
        k=k,
        insufficient_handling="cycle",
        seed=config.seed
    )

    val_sampler = PKBatchSampler(
        labels=val_dataset.design_labels,
        p=p,
        k=k,
        insufficient_handling="cycle",
        seed=config.seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=0,  # 0 for safe MPS memory handling
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    print(f"Batches per Epoch: Train={len(train_loader)} ({len(train_loader)*batch_size} samples), Val={len(val_loader)} ({len(val_loader)*batch_size} samples)")

    # 5. Initialize Trainer
    trainer = SareeTrainer(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device
    )

    # Check for resume
    latest_ckpt = Path(config.training.checkpoint_dir) / "latest_checkpoint.pt"
    if resume and latest_ckpt.exists():
        print(f"Resuming training from {latest_ckpt}...")
        trainer.resume(str(latest_ckpt))

    # 6. Execute Full Training Loop
    start_total_time = time.time()
    history = trainer.fit(num_epochs=config.training.epochs)
    total_duration = time.time() - start_total_time

    print("\n" + "=" * 60)
    print(f"FULL TRAINING COMPLETED IN {total_duration / 60.0:.2f} MINUTES")
    print("=" * 60)

    # 7. Save History to Checkpoint Directory
    history_file = Path(config.training.checkpoint_dir) / "training_history.json"
    with open(history_file, "w") as f:
        json.dump({
            "total_epochs": config.training.epochs,
            "total_duration_seconds": round(total_duration, 2),
            "device": str(device),
            "batch_p": p,
            "batch_k": k,
            "history": history
        }, f, indent=2)

    print(f"Full training history saved to: {history_file}")
    return history

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full Saree Recognition Training")
    parser.add_argument("--config", type=str, default="config/default.yaml", help="Path to config yaml")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint if available")
    parser.add_argument("--batch-p", type=int, default=None, help="Override P identities per batch")
    parser.add_argument("--batch-k", type=int, default=None, help="Override K samples per identity")
    args = parser.parse_args()

    train_pipeline(
        config_path=args.config,
        resume=args.resume,
        batch_p=args.batch_p,
        batch_k=args.batch_k
    )
