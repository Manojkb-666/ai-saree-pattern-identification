"""
Preprocessing module for Saree Design Recognition.
Provides documented, deterministic transformations for RGB and Grayscale views.

Mathematical formulations:
1. Grayscale luminance conversion (ITU-R BT.601-7):
   Y = 0.299 * R + 0.587 * G + 0.114 * B
2. ImageNet normalization:
   X_norm = (X - mu) / sigma
   where mu = [0.485, 0.456, 0.406], sigma = [0.229, 0.224, 0.225]
"""

from typing import Tuple, Dict, Any
import torch
import torchvision.transforms as T
from PIL import Image

# Standard ImageNet normalization parameters
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_eval_transform(image_size: int = 224) -> T.Compose:
    """
    Evaluation / inference transform:
    1. Resize image preserving aspect ratio or standard bilinear scaling
    2. Center crop to exact input dimension (H=image_size, W=image_size)
    3. Convert to float tensor [0, 1]
    4. Normalize with ImageNet channel statistics
    """
    return T.Compose([
        T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def to_grayscale_3channel(rgb_tensor: torch.Tensor) -> torch.Tensor:
    """
    Converts a normalized 3-channel RGB tensor to a 3-channel Grayscale tensor.
    De-normalizes first, applies luminance weighting, and re-normalizes.
    
    Luminance weights: Y = 0.299*R + 0.587*G + 0.114*B
    Broadcasted back to 3 channels so that shared ConvNeXt/ViT backbones can process it
    without architectural modification.
    """
    if rgb_tensor.dim() == 3:
        # Denormalize: X = X * std + mean
        mean = torch.tensor(IMAGENET_MEAN, device=rgb_tensor.device).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=rgb_tensor.device).view(3, 1, 1)
        unnorm = rgb_tensor * std + mean
        
        # Calculate luminance
        lum = 0.299 * unnorm[0:1] + 0.587 * unnorm[1:2] + 0.114 * unnorm[2:3]
        gray3 = lum.repeat(3, 1, 1)
        
        # Re-normalize
        return (gray3 - mean) / std
    elif rgb_tensor.dim() == 4:
        mean = torch.tensor(IMAGENET_MEAN, device=rgb_tensor.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=rgb_tensor.device).view(1, 3, 1, 1)
        unnorm = rgb_tensor * std + mean
        lum = 0.299 * unnorm[:, 0:1] + 0.587 * unnorm[:, 1:2] + 0.114 * unnorm[:, 2:3]
        gray3 = lum.repeat(1, 3, 1, 1)
        return (gray3 - mean) / std
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got shape {rgb_tensor.shape}")
