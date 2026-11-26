"""
Combined Multi-Objective Loss for Saree Design Recognition.
Combines Supervised Contrastive, Batch-Hard Triplet, Cross-View Consistency,
Auxiliary Classification, and Colour-Based Hard-Negative Mining.

Formulation:
    L_total = w_supcon * L_supcon
            + w_triplet * L_triplet
            + w_consist * L_consist
            + w_ce * L_ce
            + w_color * L_color_hn
"""

from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn

from losses.supcon import SupConLoss
from losses.triplet import BatchHardTripletLoss
from losses.consistency import CrossViewConsistencyLoss
from losses.classification import AuxiliaryClassificationLoss
from losses.colour_mining import ColourHardNegativeMiner
from config.schema import AppConfig

class CombinedSareeLoss(nn.Module):
    def __init__(
        self,
        supcon_weight: float = 1.0,
        supcon_temperature: float = 0.07,
        triplet_weight: float = 0.5,
        triplet_margin: float = 0.3,
        consistency_weight: float = 0.2,
        aux_classification_weight: float = 0.3,
        color_hn_weight: float = 0.1,
        color_hn_margin: float = 0.1,
        num_classes: int = 5
    ):
        super().__init__()
        self.w_supcon = supcon_weight
        self.w_triplet = triplet_weight
        self.w_consist = consistency_weight
        self.w_ce = aux_classification_weight
        self.w_color = color_hn_weight

        self.supcon_fn = SupConLoss(temperature=supcon_temperature)
        self.triplet_fn = BatchHardTripletLoss(margin=triplet_margin)
        self.consistency_fn = CrossViewConsistencyLoss(metric="cosine")
        self.classification_fn = AuxiliaryClassificationLoss(num_classes=num_classes)
        self.color_miner_fn = ColourHardNegativeMiner(margin=color_hn_margin)

    @classmethod
    def from_config(cls, config: AppConfig, num_classes: int = 5):
        cfg = config.loss
        return cls(
            supcon_weight=cfg.supcon_weight,
            supcon_temperature=cfg.supcon_temperature,
            triplet_weight=cfg.triplet_weight,
            triplet_margin=cfg.triplet_margin,
            consistency_weight=cfg.consistency_weight,
            aux_classification_weight=cfg.aux_classification_weight,
            color_hn_weight=cfg.color_hn_weight,
            color_hn_margin=cfg.color_hn_margin,
            num_classes=num_classes
        )

    def forward_validation(
        self,
        model_output: Dict[str, torch.Tensor],
        design_labels: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Computes metric losses strictly on held-out validation/test identities.
        
        Validation Protocol:
            - Supervised Contrastive Loss (SupCon): Evaluates clustering of unseen identities.
            - Batch-Hard Triplet Loss: Evaluates margin enforcement on unseen identities.
            - Cross-View Consistency Loss: Evaluates alignment between RGB and Grayscale views.
            - Auxiliary Classification Loss (CE): EXCLUDED.
              Reason: Classification head predicts training set categories. Validation design
              identities are disjoint (unseen zero-shot retrieval setting). Evaluating CE over
              training classes would either leak training class definitions or measure a
              meaningless open-set projection.
            - Colour Hard-Negative Mining: EXCLUDED.
              Reason: Curriculum mining is a training-time gradient steering mechanism. Validation
              measures intrinsic metric distances directly without dynamic negative sampling.
        
        Returns:
            Tuple of:
                - Weighted metric validation loss tensor
                - Breakdown dictionary with metric components and triplet diagnostics
        """
        z_fused = model_output["embedding"]
        z_rgb = model_output["rgb_embedding"]
        z_gray = model_output["gray_embedding"]

        # 1. Supervised Contrastive Loss
        multi_view_features = torch.stack([z_rgb, z_gray], dim=1)
        loss_supcon = self.supcon_fn(multi_view_features, design_labels)

        # 2. Batch-Hard Triplet Loss
        loss_triplet = self.triplet_fn(z_fused, design_labels)

        # 3. Cross-View Consistency Loss
        loss_consistency = self.consistency_fn(z_rgb, z_gray)

        # Total Weighted Metric Validation Loss
        val_loss = (
            self.w_supcon * loss_supcon
            + self.w_triplet * loss_triplet
            + self.w_consist * loss_consistency
        )

        triplet_stats = getattr(self.triplet_fn, "last_stats", {})

        breakdown = {
            "loss_total": round(val_loss.item(), 5),
            "loss_supcon": round(loss_supcon.item(), 5),
            "loss_triplet": round(loss_triplet.item(), 5),
            "loss_consistency": round(loss_consistency.item(), 5),
            "hardest_pos_dist": triplet_stats.get("hardest_pos_dist", 0.0),
            "hardest_neg_dist": triplet_stats.get("hardest_neg_dist", 0.0),
            "active_violations": triplet_stats.get("active_violations", 0),
            "valid_anchors": triplet_stats.get("valid_anchors", 0),
            "total_anchors": triplet_stats.get("total_anchors", 0),
            "mean_violation": triplet_stats.get("mean_violation", 0.0),
            "excluded_components": ["auxiliary_classification", "color_hard_negative_mining"]
        }

        return val_loss, breakdown

    def forward(
        self,
        model_output: Dict[str, torch.Tensor],
        design_labels: torch.Tensor,
        class_targets: torch.Tensor,
        images: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Computes weighted combination of all metric and semantic losses.
        
        Args:
            model_output: Dict with 'embedding', 'rgb_embedding', 'gray_embedding', 'class_logits'.
            design_labels: Ground truth identity labels of shape (B,).
            class_targets: Ground truth weave category labels of shape (B,).
            images: Optional RGB images (B, 3, H, W) for color feature extraction.
        
        Returns:
            Tuple of:
                - Total scalar loss tensor (with gradient graph)
                - Dictionary of component loss values (floats) for logging
        """
        z_fused = model_output["embedding"]
        z_rgb = model_output["rgb_embedding"]
        z_gray = model_output["gray_embedding"]
        logits = model_output["class_logits"]

        # 1. Supervised Contrastive Loss (applied to multi-view stack: B x 2 x D)
        multi_view_features = torch.stack([z_rgb, z_gray], dim=1)
        loss_supcon = self.supcon_fn(multi_view_features, design_labels)

        # 2. Batch-Hard Triplet Loss (applied to fused design representations)
        loss_triplet = self.triplet_fn(z_fused, design_labels)

        # 3. Cross-View Embedding Consistency Loss (pulls RGB and Grayscale views of same saree together)
        loss_consistency = self.consistency_fn(z_rgb, z_gray)

        # 4. Auxiliary Classification Loss
        loss_ce = self.classification_fn(logits, class_targets)

        # 5. Colour-Based Hard-Negative Mining Loss
        loss_color_hn, mined_negatives = self.color_miner_fn(
            embeddings=z_fused,
            labels=design_labels,
            images=images
        )

        # Total Weighted Loss
        total_loss = (
            self.w_supcon * loss_supcon
            + self.w_triplet * loss_triplet
            + self.w_consist * loss_consistency
            + self.w_ce * loss_ce
            + self.w_color * loss_color_hn
        )

        breakdown = {
            "loss_total": round(total_loss.item(), 5),
            "loss_supcon": round(loss_supcon.item(), 5),
            "loss_triplet": round(loss_triplet.item(), 5),
            "loss_consistency": round(loss_consistency.item(), 5),
            "loss_classification": round(loss_ce.item(), 5),
            "loss_color_hn": round(loss_color_hn.item(), 5),
            "mined_color_negatives_count": len(mined_negatives)
        }

        return total_loss, breakdown
