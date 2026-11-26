"""
Colour-Based Hard-Negative Mining Module.
Identifies pairs of differing saree designs that share similar chromatic palettes.
Penalizes superficial color shortcuts by enforcing metric separation between
chromatically similar but geometrically distinct saree designs.
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

class ColourHardNegativeMiner(nn.Module):
    def __init__(
        self,
        color_sim_threshold: float = 0.80,
        margin: float = 0.1,
        sigma: float = 0.25
    ):
        """
        Args:
            color_sim_threshold: Minimum chromatic similarity to consider different designs as color hard-negatives.
            margin: Desired maximum cosine similarity between different-design color-twins.
            sigma: Kernel bandwidth for Gaussian color distance.
        """
        super().__init__()
        self.color_sim_threshold = color_sim_threshold
        self.margin = margin
        self.sigma = sigma
        self.last_mined_pairs: List[Dict] = []

    def extract_color_descriptors(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extracts spatial average color vector in [0, 1] from input image tensor (B, 3, H, W).
        Handles ImageNet normalized inputs by reversing normalization.
        """
        mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
        unnorm = torch.clamp(images * std + mean, 0.0, 1.0)
        
        # Spatial global average per channel: (B, 3)
        avg_color = unnorm.mean(dim=[2, 3])
        return F.normalize(avg_color, p=2, dim=-1)

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        images: Optional[torch.Tensor] = None,
        color_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, List[Dict]]:
        """
        Args:
            embeddings: L2-normalized embeddings of shape (B, D).
            labels: Integer identity labels of shape (B,).
            images: Optional RGB image batch of shape (B, 3, H, W).
            color_features: Optional pre-extracted color descriptors (B, C).
        Returns:
            Tuple of:
                - Scalar color-based hard negative penalty loss
                - List of audited mined negative pair records
        """
        device = embeddings.device
        batch_size = embeddings.shape[0]

        # Extract color descriptors if not provided
        if color_features is None:
            if images is not None:
                color_features = self.extract_color_descriptors(images)
            else:
                # If neither color_features nor images provided, safely return zero loss
                return torch.tensor(0.0, device=device, requires_grad=True), []

        # 1. Compute pairwise color similarities via Gaussian kernel: (B, B)
        norm_colors = F.normalize(color_features, p=2, dim=-1)
        color_dist_sq = 2.0 - 2.0 * torch.matmul(norm_colors, norm_colors.T)
        color_similarity = torch.exp(-color_dist_sq / (2.0 * self.sigma ** 2))

        # 2. Build different-design mask: mask[i, j] = 1 if labels[i] != labels[j]
        labels_col = labels.contiguous().view(-1, 1)
        diff_design_mask = torch.ne(labels_col, labels_col.T)

        # 3. Identify pairs that are DIFFERENT designs but have HIGH color similarity
        color_hard_neg_mask = diff_design_mask & (color_similarity >= self.color_sim_threshold)

        # 4. Compute embedding cosine similarities
        norm_emb = F.normalize(embeddings, p=2, dim=-1)
        emb_similarity = torch.matmul(norm_emb, norm_emb.T)

        # 5. Penalize any color hard-negative whose embedding similarity exceeds the margin
        mined_pairs = []
        if color_hard_neg_mask.any():
            violating_sims = emb_similarity[color_hard_neg_mask]
            penalty = F.relu(violating_sims - self.margin)
            loss = penalty.mean()

            # Log mined pairs for audit
            indices = color_hard_neg_mask.nonzero(as_tuple=False)
            for idx in indices[:20]:  # Cap audit log to 20 samples per batch
                i, j = idx[0].item(), idx[1].item()
                mined_pairs.append({
                    "anchor_idx": i,
                    "negative_idx": j,
                    "anchor_label": int(labels[i].item()),
                    "negative_label": int(labels[j].item()),
                    "color_similarity": round(color_similarity[i, j].item(), 4),
                    "embedding_similarity": round(emb_similarity[i, j].item(), 4)
                })
        else:
            loss = torch.tensor(0.0, device=device, requires_grad=True)

        self.last_mined_pairs = mined_pairs
        return loss, mined_pairs
