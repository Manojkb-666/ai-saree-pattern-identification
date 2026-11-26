import pytest
import torch
from torch.utils.data import DataLoader
from data.dataset import SareeDataset
from data.sampling import PKBatchSampler

def test_device_batch_transfer():
    """
    Tests DataLoader batch transfer to device (MPS if available, else CPU).
    Verifies that dual-view batches move correctly and perform tensor arithmetic.
    """
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\nRunning device batch transfer test on: {device}")

    manifest_p = "data/manifests/train_manifest.json"
    dataset = SareeDataset.from_manifest_file(manifest_p, dual_view=True)
    sampler = PKBatchSampler(dataset.design_labels, p=2, k=2, insufficient_handling="cycle")
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0)

    batch = next(iter(loader))
    rgb_dev = batch["rgb"].to(device)
    gray_dev = batch["gray"].to(device)
    design_dev = batch["design_label"].to(device)

    assert rgb_dev.device.type == device.type
    assert gray_dev.device.type == device.type
    assert design_dev.device.type == device.type

    # Verify tensor operations on device
    dot_prod = (rgb_dev * gray_dev).sum(dim=[1, 2, 3])
    assert dot_prod.shape == (4,)
    assert not torch.isnan(dot_prod).any()
