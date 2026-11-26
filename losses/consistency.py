"""
Cross-View Embedding Consistency Loss.
Enforces that RGB and Grayscale representations of the same saree pattern
align in metric space, forcing the backbone to learn color-invariant weave geometry.
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossViewConsistencyLoss(nn.Module):
    def __init__(self, metric: str = "cosine"):
        """
        Args:
            metric: 'cosine' (1 - cos_sim) or 'mse' (mean squared error).
        """
        super().__init__()
        self.metric = metric.lower()

    def forward(
        self,
        rgb_embeddings: torch.Tensor,
        gray_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            rgb_embeddings: Normalized embeddings of shape (B, D).
            gray_embeddings: Normalized embeddings of shape (B, D).
        Returns:
            Scalar consistency loss.
        """
        if rgb_embeddings.shape != gray_embeddings.shape:
            raise ValueError(
                f"Shape mismatch: rgb {rgb_embeddings.shape} vs gray {gray_embeddings.shape}"
            )

        # Ensure unit L2 normalization
        z_rgb = F.normalize(rgb_embeddings, p=2, dim=-1)
        z_gray = F.normalize(gray_embeddings, p=2, dim=-1)

        if self.metric == "cosine":
            # Cosine similarity per sample in [-1, 1]
            cos_sim = (z_rgb * z_gray).sum(dim=-1)
            # Cosine distance in [0, 2]
            loss = (1.0 - cos_sim).mean()
            return loss
        elif self.metric == "mse":
            return F.mse_loss(z_rgb, z_gray)
        else:
            raise ValueError(f"Unknown metric: {self.metric}")
