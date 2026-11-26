"""
P x K Batch Sampler for Metric Learning.
Samples P distinct design identities and K images per identity in each batch.
Handles identities with insufficient images explicitly and transparently.
"""

from typing import List, Dict, Iterator
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import Sampler

class PKBatchSampler(Sampler[List[int]]):
    def __init__(
        self,
        labels: List[int],
        p: int,
        k: int,
        insufficient_handling: str = "cycle",
        seed: int = 42,
        drop_last: bool = True
    ):
        """
        Args:
            labels: List of design identity labels corresponding to each dataset index.
            p: Number of distinct identities per batch.
            k: Number of samples per identity per batch.
            insufficient_handling: Policy for identities with fewer than k samples:
                - 'cycle': Repeat existing images via modular arithmetic with runtime augmentations.
                - 'skip': Exclude identities with < k samples from training batches (transparently tracked).
                - 'raise': Raise a ValueError if any identity has < k samples.
            seed: Random seed for reproducible batch shuffling.
            drop_last: Whether to drop the remaining identities that cannot form a full P-batch.
        """
        super().__init__()
        self.labels = labels
        self.p = p
        self.k = k
        self.batch_size = p * k
        self.insufficient_handling = insufficient_handling.lower()
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

        # Group indices by identity
        self.id_to_indices: Dict[int, List[int]] = defaultdict(list)
        for idx, lbl in enumerate(labels):
            self.id_to_indices[lbl].append(idx)

        # Audit image counts per identity
        self.all_identities = sorted(list(self.id_to_indices.keys()))
        self.insufficient_identities = [
            i for i in self.all_identities if len(self.id_to_indices[i]) < self.k
        ]

        if self.insufficient_handling == "raise":
            if self.insufficient_identities:
                raise ValueError(
                    f"Found {len(self.insufficient_identities)} identities with fewer than {self.k} samples "
                    f"under 'raise' policy. Examples: {self.insufficient_identities[:5]}"
                )
            self.eligible_identities = self.all_identities

        elif self.insufficient_handling == "skip":
            self.eligible_identities = [
                i for i in self.all_identities if len(self.id_to_indices[i]) >= self.k
            ]
        elif self.insufficient_handling == "cycle":
            self.eligible_identities = self.all_identities
        else:
            raise ValueError(
                f"Unknown insufficient_handling: '{insufficient_handling}'. "
                f"Must be one of: 'cycle', 'skip', 'raise'."
            )

        if len(self.eligible_identities) < self.p:
            raise ValueError(
                f"Not enough eligible identities ({len(self.eligible_identities)}) "
                f"to form a single batch of P={self.p} identities."
            )

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.eligible_identities) // self.p
        else:
            return int(np.ceil(len(self.eligible_identities) / self.p))

    def __iter__(self) -> Iterator[List[int]]:
        # Seed generator reproducibly by epoch
        rng = np.random.RandomState(self.seed + self.epoch)
        identities = list(self.eligible_identities)
        rng.shuffle(identities)

        num_batches = len(self)
        for b_idx in range(num_batches):
            batch_ids = identities[b_idx * self.p : (b_idx + 1) * self.p]
            
            # If last batch is smaller and drop_last is False, handle gracefully
            if len(batch_ids) < self.p and self.drop_last:
                continue

            batch_indices = []
            for id_val in batch_ids:
                avail_indices = self.id_to_indices[id_val]
                
                if len(avail_indices) >= self.k:
                    # Sample k images without replacement
                    selected = rng.choice(avail_indices, size=self.k, replace=False).tolist()
                else:
                    if self.insufficient_handling == "cycle":
                        # Cycle through existing images to form k samples
                        # Independent dataset augmentation applies varied geometric/color transforms
                        selected = [avail_indices[i % len(avail_indices)] for i in range(self.k)]
                    else:
                        raise RuntimeError(f"Unexpected sample count for identity {id_val}")

                batch_indices.extend(selected)

            yield batch_indices
