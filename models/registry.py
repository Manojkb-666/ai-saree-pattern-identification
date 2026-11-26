"""
Model Factory Registry.
Instantiates architectures from AppConfig or dictionary configuration.
"""

from typing import Union, Dict, Any
import torch.nn as nn
from models.dual_view import DualViewSareeModel
from config.schema import AppConfig

def build_model(config: Union[AppConfig, Dict[str, Any]], num_classes: int = 5) -> nn.Module:
    """
    Constructs the Saree Recognition model according to configuration specifications.
    """
    if isinstance(config, AppConfig):
        cfg = config.model
    else:
        cfg = config.get("model", config)

    backbone_name = getattr(cfg, "backbone", "convnext_tiny")
    pretrained = getattr(cfg, "pretrained", True)
    embedding_dim = getattr(cfg, "embedding_dim", 128)
    hidden_dim = getattr(cfg, "projection_hidden_dim", 512)
    dropout = getattr(cfg, "dropout", 0.1)

    return DualViewSareeModel(
        backbone_name=backbone_name,
        pretrained=pretrained,
        embedding_dim=embedding_dim,
        projection_hidden_dim=hidden_dim,
        num_classes=num_classes,
        dropout=dropout
    )
