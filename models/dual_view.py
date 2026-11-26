"""
Dual-View Saree Recognition Architecture.
Integrates Siamese ConvNeXt-Tiny backbone with dual-view (RGB + Grayscale) consistency,
MLP projection head, and auxiliary weave classification head.

Mathematical Formulation:
1. Backbone Feature Extraction (Siamese shared weights W_enc):
   f_rgb = Enc(x_rgb; W_enc)   in R^{B x 768}
   f_gray = Enc(x_gray; W_enc) in R^{B x 768}

2. Projection to L2-Unit Hypersphere (Shared weights W_proj):
   z_rgb  = L2Norm(Proj(f_rgb; W_proj))   in S^{127}
   z_gray = L2Norm(Proj(f_gray; W_proj))  in S^{127}

3. Symmetrical Cross-View Fusion:
   z_fused = L2Norm(z_rgb + z_gray)       in S^{127}

4. Auxiliary Classification (Weave Category Prediction):
   y_class = Linear(f_rgb; W_cls)         in R^{B x N_classes}
"""

from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbone import ConvNeXtBackbone
from models.projector import MLPProjector
from data.preprocessing import to_grayscale_3channel

class DualViewSareeModel(nn.Module):
    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        embedding_dim: int = 128,
        projection_hidden_dim: int = 512,
        num_classes: int = 5,
        dropout: float = 0.1,
        freeze_backbone: bool = False
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes

        # Shared Siamese Backbone
        self.backbone = ConvNeXtBackbone(
            model_name=backbone_name,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone
        )
        self.feature_dim = self.backbone.feature_dim

        # Shared Metric Learning Projection Head
        self.projector = MLPProjector(
            in_dim=self.feature_dim,
            hidden_dim=projection_hidden_dim,
            out_dim=embedding_dim,
            dropout=dropout,
            normalize=True
        )

        # Auxiliary Classification Head (for multi-task weave regularization)
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def forward(
        self,
        rgb: torch.Tensor,
        gray: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for dual-view training and evaluation.
        
        Args:
            rgb: Batch of RGB images, shape (B, 3, H, W).
            gray: Optional batch of Grayscale images, shape (B, 3, H, W).
                  If None, automatically computed via ITU-R BT.601 conversion.
        
        Returns:
            Dictionary containing:
                - 'embedding': Fused L2-normalized embedding (B, 128)
                - 'rgb_embedding': RGB branch L2-normalized embedding (B, 128)
                - 'gray_embedding': Grayscale branch L2-normalized embedding (B, 128)
                - 'class_logits': Auxiliary weave classification logits (B, num_classes)
                - 'rgb_features': Pre-projection pooled RGB features (B, feature_dim)
                - 'gray_features': Pre-projection pooled Grayscale features (B, feature_dim)
        """
        # If grayscale view is not provided, compute on the fly
        if gray is None:
            gray = to_grayscale_3channel(rgb)

        # 1. Shared Siamese Backbone Extraction
        f_rgb = self.backbone(rgb)
        f_gray = self.backbone(gray)

        # 2. Shared MLP Projection Head
        z_rgb = self.projector(f_rgb)
        z_gray = self.projector(f_gray)

        # 3. Cross-View Geometric Fusion
        z_fused = F.normalize(z_rgb + z_gray, p=2, dim=-1, eps=1e-7)

        # 4. Auxiliary Classification Logits (from RGB feature)
        logits = self.classifier(f_rgb)

        return {
            "embedding": z_fused,
            "rgb_embedding": z_rgb,
            "gray_embedding": z_gray,
            "class_logits": logits,
            "rgb_features": f_rgb,
            "gray_features": f_gray
        }

    @torch.no_grad()
    def embed(
        self,
        x: torch.Tensor,
        view: str = "fused"
    ) -> torch.Tensor:
        """
        Extracts L2-normalized inference embeddings.
        Args:
            x: Input RGB tensor of shape (B, 3, H, W)
            view: 'fused', 'rgb', or 'gray'
        Returns:
            L2-normalized embedding of shape (B, embedding_dim)
        """
        self.eval()
        if view == "rgb":
            f = self.backbone(x)
            return self.projector(f)
        elif view == "gray":
            gray = to_grayscale_3channel(x)
            f = self.backbone(gray)
            return self.projector(f)
        elif view == "fused":
            out = self.forward(rgb=x)
            return out["embedding"]
        else:
            raise ValueError(f"Unknown view: '{view}'. Expected 'fused', 'rgb', or 'gray'.")
