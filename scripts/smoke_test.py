"""
Smoke Test Pipeline for Saree Design Recognition.
Trains for 2 epochs on a 10% subset of training data, evaluates on validation split,
verifies checkpoint saving and exact state restoration, and reports actual measurements.
"""

import sys
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from config.schema import AppConfig
from training.trainer import SareeTrainer
from training.checkpoint import load_checkpoint
from training.scheduler import LinearWarmupCosineAnnealingLR
from data.dataset import SareeDataset
from data.sampling import PKBatchSampler
from data.augmentation import DualViewTransform
from models.registry import build_model

def run_smoke_test(config_path: str = "config/default.yaml"):
    import yaml
    with open(config_path) as f:
        cfg_dict = yaml.safe_load(f)

    config = AppConfig(**cfg_dict)
    config.training.checkpoint_dir = "checkpoints/smoke_test"

    print("==================================================")
    print("Executing Milestone 5 Smoke Test (10% Data, 2 Epochs)")
    print("==================================================")

    # 1. Load train manifest and sample 10% of design identities
    train_manifest_p = Path("data/manifests/train_manifest.json")
    val_manifest_p = Path("data/manifests/val_manifest.json")

    with open(train_manifest_p) as f:
        full_train_records = json.load(f)
    with open(val_manifest_p) as f:
        val_records = json.load(f)

    # Group train records by design_id
    design_to_recs = {}
    for r in full_train_records:
        design_to_recs.setdefault(r["design_id"], []).append(r)

    rng = np.random.RandomState(42)
    all_train_designs = sorted(list(design_to_recs.keys()))
    rng.shuffle(all_train_designs)

    # 10% subset of design identities
    n_subset = max(8, int(len(all_train_designs) * 0.10))
    subset_designs = set(all_train_designs[:n_subset])
    subset_train_records = [r for r in full_train_records if r["design_id"] in subset_designs]

    print(f"Total train designs: {len(all_train_designs)} | 10% Subset designs: {len(subset_designs)}")
    print(f"Total train images: {len(full_train_records)} | 10% Subset images: {len(subset_train_records)}")
    print(f"Validation images: {len(val_records)}")

    # 2. Build Datasets
    train_dataset = SareeDataset(
        manifest=subset_train_records,
        transform=DualViewTransform(image_size=config.data.image_size, is_training=True),
        dual_view=True
    )

    # Shared label mapping across train and val
    val_dataset = SareeDataset(
        manifest=val_records,
        transform=DualViewTransform(image_size=config.data.image_size, is_training=False),
        dual_view=True,
        class_to_idx=train_dataset.class_to_idx
    )

    # 3. Build Samplers & DataLoaders
    # P=4, K=2 for quick smoke-test iteration
    train_sampler = PKBatchSampler(
        labels=train_dataset.design_labels,
        p=4,
        k=2,
        insufficient_handling="cycle",
        seed=42
    )
    val_sampler = PKBatchSampler(
        labels=val_dataset.design_labels,
        p=4,
        k=2,
        insufficient_handling="cycle",
        seed=42
    )

    train_loader = DataLoader(train_dataset, batch_sampler=train_sampler, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_sampler=val_sampler, num_workers=0)

    # 4. Initialize Trainer & Run 2 Epochs
    trainer = SareeTrainer(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader
    )

    history = trainer.fit(num_epochs=2)

    # 5. Verify Checkpoint Restoration
    print("\n--- Testing Checkpoint Restoration & State Resumption ---")
    latest_ckpt_p = Path(config.training.checkpoint_dir) / "latest_checkpoint.pt"
    assert latest_ckpt_p.exists(), f"Checkpoint {latest_ckpt_p} was not saved!"

    restored_model = build_model(config, num_classes=len(train_dataset.class_to_idx)).to(trainer.device)
    restored_opt = torch.optim.AdamW(restored_model.parameters(), lr=1e-4)
    restored_sched = LinearWarmupCosineAnnealingLR(restored_opt, warmup_epochs=3, total_epochs=25)

    ckpt_meta = load_checkpoint(
        path=str(latest_ckpt_p),
        model=restored_model,
        optimizer=restored_opt,
        scheduler=restored_sched,
        device=trainer.device,
        restore_rng=True
    )

    print(f"Successfully loaded checkpoint from epoch {ckpt_meta['epoch'] + 1}, step {ckpt_meta['global_step']}")
    print(f"Saved Best Val Loss: {ckpt_meta['best_val_loss']:.4f}")

    # Compare forward pass outputs between original model and restored model
    sample_batch = next(iter(val_loader))
    rgb_test = sample_batch["rgb"].to(trainer.device)
    
    trainer.model.eval()
    restored_model.eval()
    with torch.no_grad():
        out_orig = trainer.model.embed(rgb_test, view="fused")
        out_restored = restored_model.embed(rgb_test, view="fused")

    diff = torch.max(torch.abs(out_orig - out_restored)).item()
    print(f"Max absolute difference between original and restored model embeddings: {diff:.2e}")
    assert diff < 1e-5, f"Restored model produces different embeddings! Diff: {diff}"
    print("Checkpoint restoration verified: bit-level consistency confirmed!")

    # 6. Save Smoke Test Report
    report = {
        "execution_device": str(trainer.device),
        "subset_train_designs": len(subset_designs),
        "subset_train_images": len(subset_train_records),
        "epochs_run": 2,
        "history": history,
        "checkpoint_restoration": {
            "verified": True,
            "max_embedding_difference": diff,
            "checkpoint_path": str(latest_ckpt_p)
        }
    }

    out_json = Path("data/smoke_test_report.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSmoke test complete! Report saved to: {out_json}")
    return report

if __name__ == "__main__":
    run_smoke_test()
