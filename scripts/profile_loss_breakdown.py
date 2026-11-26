"""
Loss Breakdown and Gradient Flow Profiler.
Runs an empirical forward and backward pass on a representative (P=8, K=4, B=32) batch
to measure exact loss components and gradient contributions across model parameters.
"""

import json
import torch
import torch.nn.functional as F
from models.dual_view import DualViewSareeModel
from losses.combined import CombinedSareeLoss

def profile_loss_breakdown():
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Profiling loss formulation on: {device}")

    # B=32 (P=8 identities, K=4 images each)
    p, k = 8, 4
    b, d, num_classes = p * k, 128, 5
    design_labels = torch.tensor([i for i in range(p) for _ in range(k)], device=device)
    class_targets = torch.randint(0, num_classes, (b,), device=device)

    # Initialize model
    model = DualViewSareeModel(
        backbone_name="convnext_tiny",
        pretrained=False,
        embedding_dim=d,
        projection_hidden_dim=256,
        num_classes=num_classes
    ).to(device)

    loss_fn = CombinedSareeLoss(
        supcon_weight=1.0,
        supcon_temperature=0.07,
        triplet_weight=0.5,
        triplet_margin=0.3,
        consistency_weight=0.2,
        aux_classification_weight=0.3,
        color_hn_weight=0.1,
        color_hn_margin=0.1,
        num_classes=num_classes
    ).to(device)

    # Synthetic batch with diverse colors to trigger mining
    rgb = torch.randn(b, 3, 224, 224, device=device)
    gray = torch.randn(b, 3, 224, 224, device=device)

    # Forward
    model.train()
    out = model(rgb, gray)

    # Compute loss
    total_loss, breakdown = loss_fn(
        model_output=out,
        design_labels=design_labels,
        class_targets=class_targets,
        images=rgb
    )

    # Backward pass to analyze gradient flow
    model.zero_grad()
    total_loss.backward()

    # Measure gradient norms across modules
    grad_norms = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            module_name = name.split(".")[0]
            if module_name not in grad_norms:
                grad_norms[module_name] = []
            grad_norms[module_name].append(param.grad.norm(2).item())

    grad_summary = {
        mod: {
            "mean_norm": round(sum(norms) / len(norms), 6),
            "max_norm": round(max(norms), 6),
            "layer_count": len(norms)
        }
        for mod, norms in grad_norms.items()
    }

    report = {
        "batch_configuration": {
            "identities_p": p,
            "images_per_id_k": k,
            "total_batch_size": b,
            "device": str(device)
        },
        "loss_breakdown": breakdown,
        "gradient_flow_summary": grad_summary
    }

    print("\n--- Loss Breakdown ---")
    for k_loss, v_loss in breakdown.items():
        print(f"  {k_loss}: {v_loss}")

    print("\n--- Gradient Flow Summary ---")
    for mod, metrics in grad_summary.items():
        print(f"  [{mod}] layers={metrics['layer_count']}, mean_grad_norm={metrics['mean_norm']:.6f}, max_grad_norm={metrics['max_norm']:.6f}")

    with open("data/loss_profile_report.json", "w") as f:
        json.dump(report, f, indent=2)

    return report

if __name__ == "__main__":
    profile_loss_breakdown()
