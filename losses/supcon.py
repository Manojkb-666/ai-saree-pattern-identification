"""
Supervised Contrastive Loss (SupCon).
Reference: Khosla et al., "Supervised Contrastive Learning", NeurIPS 2020.
Encourages embeddings of the same saree design identity to cluster together on the unit hypersphere
while pushing embeddings of differing saree designs apart.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.07, contrast_mode: str = "all"):
        """
        Args:
            temperature: Softmax scaling temperature tau (default: 0.07).
            contrast_mode: 'all' to contrast across all views, or 'one' to contrast anchor view with others.
        """
        super().__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode

    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            features: Tensor of shape (B, D) or (B, n_views, D).
                      Must be L2-normalized along embedding dimension D.
            labels: Ground truth identity labels of shape (B,).
            mask: Optional contrastive mask of shape (B, B) where mask[i, j] = 1 if i and j share identity.
        
        Returns:
            Scalar Supervised Contrastive Loss tensor.
        """
        device = features.device

        # Handle 2D vs 3D feature shapes
        if features.dim() == 2:
            features = features.unsqueeze(1)  # (B, 1, D)

        batch_size = features.shape[0]
        n_views = features.shape[1]

        # Flatten multi-view representations into (B * n_views, D)
        features = F.normalize(features, p=2, dim=-1)
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)  # (B * n_views, D)

        if self.contrast_mode == "one":
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == "all":
            anchor_feature = contrast_feature
            anchor_count = n_views
        else:
            raise ValueError(f"Unknown contrast_mode: {self.contrast_mode}")

        total_samples = anchor_feature.shape[0]

        # Compute dot product cosine similarity matrix: (anchor_count*B, n_views*B)
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature
        )

        # For numerical stability: subtract row-wise max
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # Build positive mask: mask[i, j] = 1 if sample i and sample j share label
        if mask is None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError("Number of labels must match batch size")
            mask = torch.eq(labels, labels.T).float().to(device)

        # Tile mask for multi-view setup
        mask = mask.repeat(anchor_count, n_views)

        # Mask out self-contrast (diagonal entries)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(total_samples, device=device).view(-1, 1),
            0
        )
        mask = mask * logits_mask

        # Compute log-probabilities using log-sum-exp trick
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)

        # Count positive pairs per anchor
        positives_per_row = mask.sum(1)

        # Edge case handling: anchors with zero positive pairs in the batch
        valid_anchors = positives_per_row > 0

        if not valid_anchors.any():
            # No valid positive pairs in this batch; return 0.0 with gradient hook
            return torch.tensor(0.0, device=device, requires_grad=True)

        # Compute mean of log-likelihood over positive pairs for each valid anchor
        mean_log_prob_pos = (mask[valid_anchors] * log_prob[valid_anchors]).sum(1) / positives_per_row[valid_anchors]

        # Negative log-likelihood averaged over valid anchors
        loss = -mean_log_prob_pos.mean()

        return loss
