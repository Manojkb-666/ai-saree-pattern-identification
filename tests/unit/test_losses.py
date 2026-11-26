import pytest
import torch
import torch.nn.functional as F

from losses.supcon import SupConLoss
from losses.triplet import BatchHardTripletLoss
from losses.consistency import CrossViewConsistencyLoss
from losses.classification import AuxiliaryClassificationLoss
from losses.colour_mining import ColourHardNegativeMiner
from losses.combined import CombinedSareeLoss

def test_supcon_finite_and_gradients():
    """Verifies that SupCon computes a finite, non-negative loss and propagates gradients."""
    features = torch.randn(8, 2, 128, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])

    criterion = SupConLoss(temperature=0.07)
    loss = criterion(features, labels)

    assert torch.isfinite(loss), f"SupCon loss is not finite: {loss}"
    assert loss.item() > 0, "SupCon loss should be strictly positive"

    loss.backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    assert features.grad.abs().sum().item() > 0

def test_supcon_no_valid_positives_edge_case():
    """Verifies that SupCon handles batches where every sample is a distinct identity."""
    features = torch.randn(8, 1, 128, requires_grad=True)
    labels = torch.arange(8)  # All distinct: no positive pairs

    criterion = SupConLoss(temperature=0.07)
    loss = criterion(features, labels)

    assert torch.isfinite(loss)
    assert loss.item() == 0.0

def test_triplet_loss_finite_and_gradients():
    """Verifies Batch-Hard Triplet Loss computation and non-zero gradient backprop."""
    embeddings = torch.randn(8, 128, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])

    criterion = BatchHardTripletLoss(margin=0.3, distance_metric="euclidean")
    loss = criterion(embeddings, labels)

    assert torch.isfinite(loss)
    assert loss.item() >= 0

    loss.backward()
    assert embeddings.grad is not None
    assert torch.isfinite(embeddings.grad).all()

def test_triplet_loss_zero_when_separated():
    """Verifies that triplet loss returns 0.0 when all positives are close and negatives are distant."""
    # Construct embeddings: identical for positives, orthogonal for negatives
    e0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    e1 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    embeddings = torch.stack([e0, e0, e1, e1])
    labels = torch.tensor([0, 0, 1, 1])

    criterion = BatchHardTripletLoss(margin=0.3, distance_metric="euclidean")
    loss = criterion(embeddings, labels)

    # d(pos) = 0.0, d(neg) = sqrt(2) approx 1.414 -> loss = relu(0 - 1.414 + 0.3) = 0
    assert torch.allclose(loss, torch.tensor(0.0), atol=1e-5)

def test_consistency_loss_finite_and_gradients():
    """Verifies that CrossViewConsistencyLoss aligns RGB and Grayscale representations."""
    z_rgb = torch.randn(4, 128, requires_grad=True)
    z_gray = torch.randn(4, 128, requires_grad=True)

    criterion = CrossViewConsistencyLoss(metric="cosine")
    loss = criterion(z_rgb, z_gray)

    assert torch.isfinite(loss)
    assert 0 <= loss.item() <= 2.0

    loss.backward()
    assert z_rgb.grad is not None
    assert z_gray.grad is not None

def test_consistency_loss_zero_when_identical():
    """Verifies that identical RGB and Grayscale embeddings yield zero consistency loss."""
    z = F.normalize(torch.randn(4, 128), p=2, dim=-1)
    criterion = CrossViewConsistencyLoss(metric="cosine")
    loss = criterion(z, z)
    assert torch.allclose(loss, torch.tensor(0.0), atol=1e-5)

def test_auxiliary_classification_loss():
    """Verifies Auxiliary Cross-Entropy loss and valid_mask behavior."""
    logits = torch.randn(6, 5, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 3, 4, 0])
    valid_mask = torch.tensor([True, True, True, False, False, False])

    criterion = AuxiliaryClassificationLoss(num_classes=5)
    loss = criterion(logits, targets, valid_mask=valid_mask)

    assert torch.isfinite(loss)
    assert loss.item() > 0

    loss.backward()
    assert logits.grad is not None
    # Masked rows should have zero gradients
    assert (logits.grad[3:] == 0).all()

def test_colour_mining_different_colour_same_design_is_positive():
    """
    CRITICAL HYPOTHESIS TEST:
    Verifies that two examples with the SAME design label but DIFFERENT colours
    are treated as positives by the pipeline and NEVER penalized as negative by ColourHardNegativeMiner.
    """
    embeddings = torch.randn(2, 128)
    labels = torch.tensor([42, 42])  # SAME design identity

    # Two very different color descriptors (e.g. Red vs Green)
    color_red = torch.tensor([[1.0, 0.0, 0.0]])
    color_green = torch.tensor([[0.0, 1.0, 0.0]])
    colors = torch.cat([color_red, color_green], dim=0)

    miner = ColourHardNegativeMiner(color_sim_threshold=0.7)
    loss, mined = miner(embeddings, labels, color_features=colors)

    # Since labels are identical, diff_design_mask is False everywhere -> zero penalty, zero mined pairs
    assert loss.item() == 0.0
    assert len(mined) == 0

def test_colour_mining_similar_colour_different_design_is_negative():
    """
    CRITICAL HYPOTHESIS TEST:
    Verifies that two examples with DIFFERENT design labels but SIMILAR colours
    are correctly flagged as colour-based hard negatives.
    """
    # Two close distinct normalized embeddings (high similarity > margin 0.1)
    e1 = F.normalize(torch.randn(1, 128), p=2, dim=-1)
    e2 = F.normalize(e1 + torch.randn(1, 128) * 0.1, p=2, dim=-1)
    embeddings = torch.cat([e1, e2], dim=0).clone().detach().requires_grad_(True)
    labels = torch.tensor([1, 2])  # DIFFERENT design identities

    # Identical red colour descriptors
    color_red = torch.tensor([[1.0, 0.0, 0.0]])
    colors = torch.cat([color_red, color_red], dim=0)

    miner = ColourHardNegativeMiner(color_sim_threshold=0.7, margin=0.1)
    loss, mined = miner(embeddings, labels, color_features=colors)

    assert len(mined) > 0, "Should have mined at least one color hard-negative pair!"
    assert loss.item() > 0, "Should penalize different designs sharing identical colour and embedding!"

    loss.backward()
    assert embeddings.grad is not None
    assert embeddings.grad.abs().sum().item() > 0

def test_combined_loss_breakdown_and_backward():
    """Verifies that CombinedSareeLoss computes all components and enables clean backward pass."""
    b, d, num_classes = 8, 128, 5
    z_fused = F.normalize(torch.randn(b, d), p=2, dim=-1).detach().requires_grad_(True)
    z_rgb = F.normalize(torch.randn(b, d), p=2, dim=-1).detach().requires_grad_(True)
    z_gray = F.normalize(torch.randn(b, d), p=2, dim=-1).detach().requires_grad_(True)
    logits = torch.randn(b, num_classes, requires_grad=True)

    model_output = {
        "embedding": z_fused,
        "rgb_embedding": z_rgb,
        "gray_embedding": z_gray,
        "class_logits": logits
    }
    design_labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    class_targets = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    dummy_images = torch.randn(b, 3, 224, 224)

    loss_fn = CombinedSareeLoss(
        supcon_weight=1.0,
        triplet_weight=0.5,
        consistency_weight=0.2,
        aux_classification_weight=0.3,
        color_hn_weight=0.1,
        num_classes=num_classes
    )

    total_loss, breakdown = loss_fn(
        model_output=model_output,
        design_labels=design_labels,
        class_targets=class_targets,
        images=dummy_images
    )

    assert torch.isfinite(total_loss)
    assert total_loss.item() > 0

    expected_keys = [
        "loss_total", "loss_supcon", "loss_triplet",
        "loss_consistency", "loss_classification",
        "loss_color_hn", "mined_color_negatives_count"
    ]
    for k in expected_keys:
        assert k in breakdown

    total_loss.backward()
    assert z_fused.grad is not None
    assert z_rgb.grad is not None
    assert z_gray.grad is not None
    assert logits.grad is not None

def test_losses_mps_compatibility():
    """Verifies that the entire combined loss executes natively on Apple Silicon MPS."""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    b, d = 4, 128

    model_output = {
        "embedding": F.normalize(torch.randn(b, d, device=device), p=2, dim=-1).detach().requires_grad_(True),
        "rgb_embedding": F.normalize(torch.randn(b, d, device=device), p=2, dim=-1).detach().requires_grad_(True),
        "gray_embedding": F.normalize(torch.randn(b, d, device=device), p=2, dim=-1).detach().requires_grad_(True),
        "class_logits": torch.randn(b, 5, device=device, requires_grad=True)
    }
    design_labels = torch.tensor([0, 0, 1, 1], device=device)
    class_targets = torch.tensor([0, 0, 1, 1], device=device)
    images = torch.randn(b, 3, 224, 224, device=device)

    loss_fn = CombinedSareeLoss(num_classes=5).to(device)
    total_loss, breakdown = loss_fn(model_output, design_labels, class_targets, images)

    assert torch.isfinite(total_loss)
    total_loss.backward()
    assert model_output["embedding"].grad is not None
