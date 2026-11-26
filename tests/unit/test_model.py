import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.dual_view import DualViewSareeModel
from models.registry import build_model
from config.schema import AppConfig
from data.dataset import SareeDataset
from data.sampling import PKBatchSampler
from training.memory_tracker import MemoryTracker, batch_fallback

@pytest.fixture
def model():
    return DualViewSareeModel(
        backbone_name="convnext_tiny",
        pretrained=False,  # Fast unit test instantiation
        embedding_dim=128,
        projection_hidden_dim=256,
        num_classes=5
    )

def test_model_forward_shapes(model):
    """Verifies that forward pass produces exact expected tensor shapes."""
    b, c, h, w = 4, 3, 224, 224
    rgb = torch.randn(b, c, h, w)
    gray = torch.randn(b, c, h, w)

    out = model(rgb, gray)
    assert out["embedding"].shape == (b, 128)
    assert out["rgb_embedding"].shape == (b, 128)
    assert out["gray_embedding"].shape == (b, 128)
    assert out["class_logits"].shape == (b, 5)
    assert out["rgb_features"].shape == (b, 768)
    assert out["gray_features"].shape == (b, 768)

def test_embedding_l2_normalization(model):
    """Verifies that all output embeddings lie strictly on the unit hypersphere S^127."""
    rgb = torch.randn(8, 3, 224, 224)
    out = model(rgb)

    for key in ["embedding", "rgb_embedding", "gray_embedding"]:
        norms = torch.norm(out[key], p=2, dim=-1)
        expected = torch.ones_like(norms)
        assert torch.allclose(norms, expected, atol=1e-5), f"Norms for {key} deviate from 1.0"

def test_gradient_flow_both_views():
    """
    Verifies that gradients flow back to the shared backbone through BOTH
    the RGB path and the Grayscale path independently.
    """
    model = DualViewSareeModel(
        backbone_name="convnext_tiny",
        pretrained=False,
        embedding_dim=128,
        projection_hidden_dim=256,
        num_classes=5
    )
    rgb = torch.randn(2, 3, 224, 224)
    gray = torch.randn(2, 3, 224, 224)

    # 1. Test RGB-only gradient flow
    model.zero_grad()
    out = model(rgb, gray)
    loss_rgb = out["rgb_embedding"].sum()
    loss_rgb.backward(retain_graph=True)
    
    # Check that backbone weights received gradient from RGB branch
    rgb_grad_norm = next(model.backbone.parameters()).grad.abs().sum().item()
    assert rgb_grad_norm > 0, "No gradient flow through RGB view!"

    # 2. Test Grayscale-only gradient flow
    model.zero_grad()
    loss_gray = out["gray_embedding"].sum()
    loss_gray.backward()
    
    gray_grad_norm = next(model.backbone.parameters()).grad.abs().sum().item()
    assert gray_grad_norm > 0, "No gradient flow through Grayscale view!"

def test_inference_embed_modes(model):
    """Verifies that inference embed() supports fused, rgb, and gray modes."""
    x = torch.randn(2, 3, 224, 224)
    
    emb_fused = model.embed(x, view="fused")
    emb_rgb = model.embed(x, view="rgb")
    emb_gray = model.embed(x, view="gray")

    assert emb_fused.shape == (2, 128)
    assert emb_rgb.shape == (2, 128)
    assert emb_gray.shape == (2, 128)

    assert torch.allclose(torch.norm(emb_fused, p=2, dim=-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(torch.norm(emb_rgb, p=2, dim=-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(torch.norm(emb_gray, p=2, dim=-1), torch.ones(2), atol=1e-5)

def test_one_training_step():
    """
    Executes one complete training iteration on a real batch (P=8, K=4, B=32)
    using DataLoader, PKBatchSampler, and AdamW optimizer.
    """
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\nExecuting single training step test on: {device}")

    model = DualViewSareeModel(
        backbone_name="convnext_tiny",
        pretrained=False,
        embedding_dim=128,
        projection_hidden_dim=256,
        num_classes=5
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ce_loss_fn = nn.CrossEntropyLoss()

    manifest_p = "data/manifests/train_manifest.json"
    dataset = SareeDataset.from_manifest_file(manifest_p, dual_view=True)
    p = 4 if device.type == "mps" else 8
    k = 4
    sampler = PKBatchSampler(dataset.design_labels, p=p, k=k, insufficient_handling="cycle")
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0)

    # Fetch one batch
    batch = next(iter(loader))
    rgb = batch["rgb"].to(device)
    gray = batch["gray"].to(device)
    class_targets = batch["class_label"].to(device)

    assert rgb.shape == (p * k, 3, 224, 224)
    assert gray.shape == (p * k, 3, 224, 224)

    # Forward
    model.train()
    optimizer.zero_grad()
    out = model(rgb, gray)

    # Dummy loss: Cross-Entropy + Cross-view MSE consistency
    cls_loss = ce_loss_fn(out["class_logits"], class_targets)
    consistency_loss = nn.functional.mse_loss(out["rgb_embedding"], out["gray_embedding"])
    total_loss = cls_loss + 0.5 * consistency_loss

    assert not torch.isnan(total_loss), "Loss computed NaN!"

    # Backward and optimizer step
    total_loss.backward()
    optimizer.step()

    print(f"Step successful. Loss: {total_loss.item():.4f}")

def test_memory_tracker_and_fallback():
    """Verifies memory tracking and batch-fallback logic."""
    device = torch.device("cpu")
    tracker = MemoryTracker(device)
    info = tracker.get_memory_info()
    assert "ram_used_gb" in info
    assert info["ram_used_gb"] > 0

    # Test batch fallback: (8, 4) -> (4, 4) -> (2, 4) -> (2, 2)
    p1, k1 = batch_fallback(8, 4)
    assert (p1, k1) == (4, 4)

    p2, k2 = batch_fallback(4, 4)
    assert (p2, k2) == (4, 2)

    p3, k3 = batch_fallback(4, 2)
    assert (p3, k3) == (2, 2)
