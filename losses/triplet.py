"""
Batch-Hard Triplet Loss for Metric Learning.
Reference: Hermans et al., "In Defense of the Triplet Loss for Person Re-Identification", 2017.
Selects the hardest positive and hardest negative for every anchor in the batch.
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

class BatchHardTripletLoss(nn.Module):
    def __init__(self, margin: float = 0.3, distance_metric: str = "euclidean"):
        """
        Args:
            margin: Triplet hinge margin alpha (default: 0.3).
            distance_metric: 'euclidean' on L2-normalized embeddings or 'cosine'.
        """
        super().__init__()
        self.margin = margin
        self.distance_metric = distance_metric.lower()

    def compute_pairwise_distances(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Computes pairwise distance matrix for L2-normalized embeddings.
        For unit vectors u, v in S^{D-1}:
            ||u - v||_2^2 = ||u||^2 + ||v||^2 - 2(u . v) = 2 - 2(u . v)
        We clamp the inner argument with eps=1e-12 to prevent zero-distance sqrt NaN gradients.
        """
        norm_emb = F.normalize(embeddings, p=2, dim=-1)
        sim = torch.matmul(norm_emb, norm_emb.T)  # Cosine similarities in [-1, 1]

        if self.distance_metric == "euclidean":
            dist_sq = 2.0 - 2.0 * sim
            dist = torch.sqrt(torch.clamp(dist_sq, min=1e-12))
            return dist
        elif self.distance_metric == "cosine":
            return 1.0 - sim
        else:
            raise ValueError(f"Unknown distance_metric: {self.distance_metric}")

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: Tensor of shape (B, D).
            labels: 1D tensor of ground truth identity labels of shape (B,).
        Returns:
            Scalar batch-hard triplet loss.
        """
        device = embeddings.device
        batch_size = embeddings.shape[0]

        # 1. Compute pairwise distance matrix (B, B)
        dist_mat = self.compute_pairwise_distances(embeddings)

        # 2. Positive & Negative masks
        labels = labels.contiguous().view(-1, 1)
        pos_mask = torch.eq(labels, labels.T)  # True where labels match
        neg_mask = torch.logical_not(pos_mask)  # True where labels differ

        # Remove self-comparisons from positive mask
        eye_mask = torch.eye(batch_size, dtype=torch.bool, device=device)
        pos_mask = pos_mask & (~eye_mask)

        # 3. Hardest Positive for each anchor: max distance among positive samples
        # For entries that are not positive, set distance to -infinity before max
        dist_pos = dist_mat.clone()
        dist_pos[~pos_mask] = -1e9
        hardest_pos, _ = torch.max(dist_pos, dim=1)

        # 4. Hardest Negative for each anchor: min distance among negative samples
        # For entries that are not negative, set distance to +infinity before min
        dist_neg = dist_mat.clone()
        dist_neg[~neg_mask] = 1e9
        hardest_neg, _ = torch.min(dist_neg, dim=1)

        # 5. Filter anchors that have at least 1 valid positive and 1 valid negative
        has_pos = pos_mask.any(dim=1)
        has_neg = neg_mask.any(dim=1)
        valid_anchors = has_pos & has_neg

        if not valid_anchors.any():
            self.last_stats = {
                "hardest_pos_dist": 0.0,
                "hardest_neg_dist": 0.0,
                "active_violations": 0,
                "valid_anchors": 0,
                "total_anchors": int(batch_size),
                "mean_violation": 0.0
            }
            return torch.tensor(0.0, device=device, requires_grad=True)

        # 6. Hinge loss over valid anchors
        violations = hardest_pos[valid_anchors] - hardest_neg[valid_anchors] + self.margin
        triplet_loss = F.relu(violations)

        # Diagnostic tracking
        active_violations_count = int((violations > 0).sum().item())
        self.last_stats = {
            "hardest_pos_dist": float(hardest_pos[valid_anchors].mean().item()),
            "hardest_neg_dist": float(hardest_neg[valid_anchors].mean().item()),
            "active_violations": active_violations_count,
            "valid_anchors": int(valid_anchors.sum().item()),
            "total_anchors": int(batch_size),
            "mean_violation": float(violations.mean().item())
        }

        return triplet_loss.mean()
