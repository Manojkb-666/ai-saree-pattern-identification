"""
Backbone architectures for Saree Design Recognition.
Supports ConvNeXt-Tiny (baseline), ViT-Small, ResNet-50, and EfficientNet-B2 via timm.
"""

from typing import Tuple
import torch
import torch.nn as nn
import timm

class ConvNeXtBackbone(nn.Module):
    def __init__(
        self,
        model_name: str = "convnext_tiny",
        pretrained: bool = True,
        freeze_backbone: bool = False
    ):
        super().__init__()
        self.model_name = model_name
        self.pretrained = pretrained
        
        # Load timm model with pooled features (num_classes=0)
        self.encoder = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0
        )
        self.feature_dim = self.encoder.num_features

        if freeze_backbone:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, 3, H, W)
        Returns:
            Pooled feature tensor of shape (B, feature_dim)
        """
        return self.encoder(x)

    def unfreeze(self):
        for param in self.encoder.parameters():
            param.requires_grad = True

    def freeze(self):
        for param in self.encoder.parameters():
            param.requires_grad = False
