"""
Data augmentation pipelines for Saree Design Recognition.
Designed to learn color-invariant geometric weave representations.
"""

from typing import Tuple
import torch
import torchvision.transforms as T
from data.preprocessing import IMAGENET_MEAN, IMAGENET_STD

class DualViewTransform:
    """
    Produces paired (RGB, Grayscale) views with identical geometric cropping/flipping
    so that geometric design features align 1-to-1 between views, while chromatic features
    diverge.
    """
    def __init__(self, image_size: int = 224, is_training: bool = True):
        self.image_size = image_size
        self.is_training = is_training
        
        if is_training:
            # Common geometric transformations
            self.geometric = T.Compose([
                T.RandomResizedCrop(image_size, scale=(0.7, 1.0), interpolation=T.InterpolationMode.BILINEAR),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(degrees=10)
            ])
            # Color jitter applied exclusively to the RGB view to simulate diverse colorways
            self.color_jitter = T.ColorJitter(
                brightness=0.3,
                contrast=0.3,
                saturation=0.4,
                hue=0.3
            )
        else:
            self.geometric = T.Compose([
                T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BILINEAR)
            ])
            self.color_jitter = None

        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        self.to_grayscale = T.Grayscale(num_output_channels=3)

    def __call__(self, img) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. Apply shared geometric transform (ensures spatial motif alignment)
        geom_img = self.geometric(img)

        # 2. RGB view: apply color perturbation, convert to tensor, normalize
        if self.color_jitter is not None:
            rgb_img = self.color_jitter(geom_img)
        else:
            rgb_img = geom_img
        
        rgb_tensor = self.normalize(self.to_tensor(rgb_img))

        # 3. Grayscale view: convert spatial crop to 3-channel grayscale, normalize
        gray_img = self.to_grayscale(geom_img)
        gray_tensor = self.normalize(self.to_tensor(gray_img))

        return rgb_tensor, gray_tensor
