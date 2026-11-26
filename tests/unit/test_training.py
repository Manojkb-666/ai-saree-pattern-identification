import pytest
import os
import random
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

from training.reproducibility import set_seed, seed_worker, get_environment_manifest
from training.scheduler import LinearWarmupCosineAnnealingLR
from training.checkpoint import save_checkpoint, load_checkpoint

def test_reproducibility_seed():
    """Verifies that set_seed ensures deterministic random generation."""
    set_seed(42)
    py_rand_1 = random.random()
    np_rand_1 = np.random.rand(4)
    torch_rand_1 = torch.randn(4)

    set_seed(42)
    py_rand_2 = random.random()
    np_rand_2 = np.random.rand(4)
    torch_rand_2 = torch.randn(4)

    assert py_rand_1 == py_rand_2
    assert np.allclose(np_rand_1, np_rand_2)
    assert torch.allclose(torch_rand_1, torch_rand_2)

def test_scheduler_warmup_and_cosine():
    """
    Verifies the complete 25-epoch learning rate schedule:
    - Linear warmup from lr_min (1e-6) to lr_max (1e-4) over 3 warmup epochs.
    - Peak LR at epoch index 3 (Epoch 4) is exactly 1e-4.
    - LR never exceeds configured max LR 1e-4.
    - Cosine decay down to lr_min (1e-6) at the final epoch (Epoch 25).
    - optimizer.step() is called before scheduler.step() to ensure correct PyTorch ordering.
    """
    model = nn.Linear(10, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = LinearWarmupCosineAnnealingLR(
        optimizer=optimizer,
        warmup_epochs=3,
        total_epochs=25,
        lr_min=1e-6,
        warmup_start_lr=1e-6
    )

    lrs = []
    for epoch in range(25):
        current_lr = scheduler.get_lr()[0]
        lrs.append(current_lr)
        # Ensure optimizer.step() precedes scheduler.step()
        optimizer.step()
        scheduler.step()

    # 1. Length & boundary checks
    assert len(lrs) == 25, f"Expected 25 epochs, got {len(lrs)}"
    assert math_close(lrs[0], 1e-6, tol=1e-8), f"Initial LR should be 1e-6, got {lrs[0]}"
    assert math_close(lrs[3], 1e-4, tol=1e-8), f"Warmup peak at epoch 4 (idx 3) should be 1e-4, got {lrs[3]}"
    assert math_close(lrs[24], 1e-6, tol=1e-8), f"Final LR should be 1e-6, got {lrs[24]}"

    # 2. Maximum bound: LR must never exceed configured 1e-4
    max_observed_lr = max(lrs)
    assert max_observed_lr <= 1e-4 + 1e-9, f"LR exceeded max! Max observed: {max_observed_lr}"
    assert min(lrs) >= 1e-6 - 1e-9, f"LR fell below min! Min observed: {min(lrs)}"

    # 3. Monotonic warmup for epochs 0..3
    for i in range(3):
        assert lrs[i + 1] > lrs[i], f"Warmup should be strictly increasing at step {i}"

    # 4. Monotonic cosine decay for epochs 3..24
    for i in range(3, 24):
        assert lrs[i + 1] <= lrs[i], f"Decay should be non-increasing at step {i}"

def math_close(a, b, tol=1e-5):
    return abs(a - b) <= tol

def test_validation_loss_metric_formulation():
    """
    Verifies that validation loss:
    1. Strictly computes metric losses (SupCon, Triplet, Consistency).
    2. Excludes auxiliary CE and Colour Hard-Negative Mining.
    3. The reported total validation loss exactly equals the weighted sum of its components.
    4. Populates detailed triplet diagnostics.
    """
    from losses.combined import CombinedSareeLoss
    loss_fn = CombinedSareeLoss(
        supcon_weight=1.0,
        triplet_weight=0.5,
        consistency_weight=0.2,
        aux_classification_weight=0.3,
        color_hn_weight=0.1
    )

    B, D = 8, 128
    dummy_model_out = {
        "embedding": torch.randn(B, D),
        "rgb_embedding": torch.randn(B, D),
        "gray_embedding": torch.randn(B, D),
        "class_logits": torch.randn(B, 5)
    }
    # 4 identities, 2 images each (P=4, K=2)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)

    val_loss, breakdown = loss_fn.forward_validation(dummy_model_out, labels)

    # 1. Check excluded components
    assert "auxiliary_classification" in breakdown["excluded_components"]
    assert "color_hard_negative_mining" in breakdown["excluded_components"]

    # 2. Verify weighted sum equality: val_loss == 1.0 * supcon + 0.5 * triplet + 0.2 * consistency
    expected_val_loss = (
        1.0 * breakdown["loss_supcon"]
        + 0.5 * breakdown["loss_triplet"]
        + 0.2 * breakdown["loss_consistency"]
    )
    assert abs(breakdown["loss_total"] - expected_val_loss) < 1e-4

    # 3. Verify triplet diagnostics
    assert "hardest_pos_dist" in breakdown
    assert "hardest_neg_dist" in breakdown
    assert "active_violations" in breakdown
    assert "valid_anchors" in breakdown
    assert breakdown["valid_anchors"] == B

def test_gradient_clipping():
    """Verifies that gradient clipping enforces max_norm=1.0 on large gradients."""
    model = nn.Linear(10, 2)
    x = torch.randn(4, 10)
    out = model(x) * 1000.0  # Massive scaling to induce huge gradients
    loss = out.sum()
    loss.backward()

    norm_before = nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf")).item()
    assert norm_before > 1.0

    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    norm_after = torch.norm(
        torch.stack([torch.norm(p.grad.detach(), 2) for p in model.parameters() if p.grad is not None]),
        2
    ).item()
    assert norm_after <= 1.0001

def test_checkpoint_save_and_load(tmp_path):
    """Verifies that checkpoint saving and loading restores exact model weights."""
    model_orig = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    optimizer_orig = torch.optim.Adam(model_orig.parameters(), lr=1e-3)
    scheduler_orig = LinearWarmupCosineAnnealingLR(optimizer_orig, warmup_epochs=2, total_epochs=5)

    # Fake training step
    x = torch.randn(2, 8)
    loss = model_orig(x).sum()
    loss.backward()
    optimizer_orig.step()
    scheduler_orig.step()

    ckpt_file = tmp_path / "test_ckpt.pt"
    save_checkpoint(
        path=str(ckpt_file),
        epoch=1,
        global_step=10,
        model=model_orig,
        optimizer=optimizer_orig,
        scheduler=scheduler_orig,
        val_loss=0.45,
        best_val_loss=0.45,
        config={"test": True}
    )

    # New model with different random weights
    model_loaded = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    optimizer_loaded = torch.optim.Adam(model_loaded.parameters(), lr=1e-3)
    scheduler_loaded = LinearWarmupCosineAnnealingLR(optimizer_loaded, warmup_epochs=2, total_epochs=5)

    # Confirm weights differ before load
    w_diff_pre = torch.max(torch.abs(model_orig[0].weight - model_loaded[0].weight)).item()
    assert w_diff_pre > 0.0

    ckpt_meta = load_checkpoint(
        path=str(ckpt_file),
        model=model_loaded,
        optimizer=optimizer_loaded,
        scheduler=scheduler_loaded
    )

    assert ckpt_meta["epoch"] == 1
    assert ckpt_meta["global_step"] == 10
    assert ckpt_meta["val_loss"] == 0.45

    # Confirm weights are identical after load
    w_diff_post = torch.max(torch.abs(model_orig[0].weight - model_loaded[0].weight)).item()
    assert w_diff_post == 0.0
