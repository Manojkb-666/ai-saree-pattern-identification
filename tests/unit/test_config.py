import pytest
from pathlib import Path
import yaml
from config.schema import AppConfig

def test_load_default_config(sample_config):
    assert sample_config.model.backbone == "convnext_tiny"
    assert sample_config.model.embedding_dim == 128
    assert sample_config.loss.supcon_weight > 0
    assert sample_config.loss.triplet_margin == 0.3
    assert sample_config.training.epochs > 0
    assert sample_config.data.batch_p > 0
    assert sample_config.data.batch_k > 0

def test_config_validation_error():
    with pytest.raises(Exception):
        # Invalid config missing required 'data' field
        AppConfig(seed=42)
