"""
Learning Rate Scheduler with Linear Warmup and Cosine Annealing.
Provides smooth warmup from lr_min to lr_max, followed by cosine decay down to lr_min.
"""

import math
from typing import List
from torch.optim.lr_scheduler import _LRScheduler

class LinearWarmupCosineAnnealingLR(_LRScheduler):
    def __init__(
        self,
        optimizer,
        warmup_epochs: int = 3,
        total_epochs: int = 25,
        lr_min: float = 1e-6,
        warmup_start_lr: float = 1e-6,
        last_epoch: int = -1
    ):
        self.warmup_epochs = max(1, warmup_epochs)
        self.total_epochs = max(self.warmup_epochs + 1, total_epochs)
        self.lr_min = lr_min
        self.warmup_start_lr = warmup_start_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        curr_epoch = self.last_epoch
        lrs = []

        for base_lr in self.base_lrs:
            if curr_epoch < self.warmup_epochs:
                # Linear warmup: from warmup_start_lr up to base_lr
                alpha = curr_epoch / float(self.warmup_epochs)
                lr = self.warmup_start_lr + alpha * (base_lr - self.warmup_start_lr)
            else:
                # Cosine annealing decay: from base_lr down to lr_min
                t_cur = curr_epoch - self.warmup_epochs
                t_max = max(1, self.total_epochs - self.warmup_epochs - 1)
                cos_val = math.cos(math.pi * min(t_cur, t_max) / float(t_max))
                lr = self.lr_min + 0.5 * (base_lr - self.lr_min) * (1.0 + cos_val)

            lrs.append(max(self.lr_min, lr))

        return lrs
