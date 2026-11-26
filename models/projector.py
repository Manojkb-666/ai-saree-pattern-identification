"""
Projection Head for Metric Learning.
Projects high-dimensional backbone features onto an L2-normalized unit hypersphere.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class MLPProjector(nn.Module):
    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 512,
        out_dim: int = 128,
        dropout: float = 0.1,
        normalize: bool = True
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.normalize = normalize

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, out_dim, bias=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, in_dim)
        Returns:
            Normalized embedding of shape (B, out_dim)
        """
        p = self.net(x)
        if self.normalize:
            return F.normalize(p, p=2, dim=-1, eps=1e-7)
        return p
