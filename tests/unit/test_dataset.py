import pytest
import torch
from pathlib import Path
from data.dataset import SareeDataset
from data.augmentation import DualViewTransform
from data.preprocessing import get_eval_transform

@pytest.fixture
def train_manifest_path():
    p = Path("data/manifests/train_manifest.json")
    assert p.exists(), "train_manifest.json must exist"
    return str(p)

def test_saree_dataset_loading_dual_view(train_manifest_path):
    dataset = SareeDataset.from_manifest_file(train_manifest_path, dual_view=True)
    assert len(dataset) > 0

    item = dataset[0]
    assert "rgb" in item
    assert "gray" in item
    assert "design_label" in item
    assert "class_label" in item

    assert item["rgb"].shape == (3, 224, 224)
    assert item["gray"].shape == (3, 224, 224)
    assert isinstance(item["design_label"], torch.Tensor)
    assert isinstance(item["class_label"], torch.Tensor)

def test_saree_dataset_eval_transform(train_manifest_path):
    dataset = SareeDataset.from_manifest_file(train_manifest_path, dual_view=False)
    item = dataset[0]
    assert item["rgb"].shape == (3, 224, 224)
    assert "gray" not in item

def test_saree_dataset_label_consistency(train_manifest_path):
    dataset = SareeDataset.from_manifest_file(train_manifest_path, dual_view=True)
    n_designs = len(dataset.design_to_idx)
    n_classes = len(dataset.class_to_idx)

    for i in range(min(50, len(dataset))):
        d_lbl = dataset.design_labels[i]
        c_lbl = dataset.class_labels[i]
        assert 0 <= d_lbl < n_designs
        assert 0 <= c_lbl < n_classes
