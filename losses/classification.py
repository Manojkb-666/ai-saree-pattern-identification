"""
Auxiliary Multi-Task Classification Loss.
Provides auxiliary semantic regularization over weave categories (or training identities)
without causing metric leakage to held-out test identities.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class AuxiliaryClassificationLoss(nn.Module):
    def __init__(self, label_smoothing: float = 0.0, num_classes: int = 5):
        """
        Args:
            label_smoothing: Smoothing parameter epsilon in [0, 1].
            num_classes: Number of target categories.
        """
        super().__init__()
        self.label_smoothing = label_smoothing
        self.num_classes = num_classes
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            logits: Classification logits of shape (B, num_classes).
            targets: Integer class indices of shape (B,).
            valid_mask: Optional boolean mask (B,) indicating samples eligible for loss
                        (guarantees held-out/unlabeled samples never leak gradients).
        Returns:
            Scalar Cross-Entropy loss.
        """
        if valid_mask is not None:
            if not valid_mask.any():
                return torch.tensor(0.0, device=logits.device, requires_grad=True)
            logits = logits[valid_mask]
            targets = targets[valid_mask]

        if logits.shape[0] == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        return self.criterion(logits, targets)
