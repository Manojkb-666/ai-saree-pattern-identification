"""
PyTorch Dataset for Saree Design Recognition.
Supports dual-view (RGB + Grayscale) transformations and multi-task labels (design_id + class_name).
"""

import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Callable
from PIL import Image
import torch
from torch.utils.data import Dataset

from data.augmentation import DualViewTransform
from data.preprocessing import get_eval_transform

class SareeDataset(Dataset):
    def __init__(
        self,
        manifest: List[Dict],
        transform: Optional[Callable] = None,
        dual_view: bool = True,
        design_to_idx: Optional[Dict[str, int]] = None,
        class_to_idx: Optional[Dict[str, int]] = None
    ):
        """
        Args:
            manifest: List of record dicts containing at least 'image_path', 'design_id', and 'class_name'.
            transform: Transformation callable. If None, defaults to DualViewTransform(is_training=False).
            dual_view: Whether to yield paired (RGB, Grayscale) tensors.
            design_to_idx: Optional pre-defined mapping from design_id string to integer index.
            class_to_idx: Optional pre-defined mapping from class_name string to integer index.
        """
        self.records = manifest
        self.dual_view = dual_view
        
        if transform is not None:
            self.transform = transform
        else:
            self.transform = DualViewTransform(is_training=False) if dual_view else get_eval_transform()

        # Build or use existing label mappings
        if design_to_idx is None:
            unique_designs = sorted(list({r["design_id"] for r in self.records}))
            self.design_to_idx = {d: i for i, d in enumerate(unique_designs)}
        else:
            self.design_to_idx = design_to_idx

        if class_to_idx is None:
            unique_classes = sorted(list({r["class_name"] for r in self.records}))
            self.class_to_idx = {c: i for i, c in enumerate(unique_classes)}
        else:
            self.class_to_idx = class_to_idx

        self.idx_to_design = {i: d for d, i in self.design_to_idx.items()}
        self.idx_to_class = {i: c for c, i in self.class_to_idx.items()}

        # Array of design labels aligned with indices (for Sampler)
        self.design_labels = [self.design_to_idx[r["design_id"]] for r in self.records]
        self.class_labels = [self.class_to_idx[r["class_name"]] for r in self.records]

    @classmethod
    def from_manifest_file(cls, manifest_path: str, **kwargs):
        path = Path(manifest_path).resolve()
        with open(path, "r") as f:
            manifest = json.load(f)
        return cls(manifest=manifest, **kwargs)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img_path = rec["image_path"]
        
        try:
            with Image.open(img_path) as img:
                img_rgb = img.convert("RGB")
        except Exception as e:
            raise IOError(f"Error opening image at {img_path}: {e}")

        design_target = self.design_labels[idx]
        class_target = self.class_labels[idx]

        if self.dual_view:
            rgb_tensor, gray_tensor = self.transform(img_rgb)
            return {
                "rgb": rgb_tensor,
                "gray": gray_tensor,
                "design_label": torch.tensor(design_target, dtype=torch.long),
                "class_label": torch.tensor(class_target, dtype=torch.long),
                "path": img_path,
                "design_id": rec["design_id"],
                "class_name": rec["class_name"]
            }
        else:
            tensor = self.transform(img_rgb)
            return {
                "rgb": tensor,
                "design_label": torch.tensor(design_target, dtype=torch.long),
                "class_label": torch.tensor(class_target, dtype=torch.long),
                "path": img_path,
                "design_id": rec["design_id"],
                "class_name": rec["class_name"]
            }
