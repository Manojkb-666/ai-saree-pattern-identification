import pytest
import numpy as np
import torch
from PIL import Image
import yaml
from pathlib import Path
from config.schema import AppConfig

@pytest.fixture
def dummy_image():
    """Generates a dummy 224x224 RGB PIL image with high-frequency textile-like patterns."""
    arr = (np.random.rand(224, 224, 3) * 255).astype(np.uint8)
    return Image.fromarray(arr)

@pytest.fixture
def dummy_batch():
    """Generates a dummy batch of 8 images (B=8, C=3, H=224, W=224)."""
    return torch.randn(8, 3, 224, 224)

@pytest.fixture
def dummy_embeddings():
    """Generates L2-normalized dummy embeddings (B=8, D=256)."""
    emb = torch.randn(8, 256)
    return torch.nn.functional.normalize(emb, p=2, dim=1)

@pytest.fixture
def sample_config():
    """Loads default configuration into Pydantic schema."""
    config_path = Path(__file__).parent.parent / "config" / "default.yaml"
    with open(config_path, "r") as f:
        cfg_dict = yaml.safe_load(f)
    return AppConfig(**cfg_dict)
