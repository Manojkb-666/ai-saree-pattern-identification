import pytest
from collections import Counter
import torch
from torch.utils.data import DataLoader
from data.sampling import PKBatchSampler
from data.dataset import SareeDataset

def test_pk_batch_sampler_shapes_and_identities():
    """Verifies that each batch has P distinct identities and K samples each."""
    # Synthetic labels: 10 identities with 5 samples each
    labels = [i for i in range(10) for _ in range(5)]
    p = 4
    k = 3
    sampler = PKBatchSampler(labels, p=p, k=k, insufficient_handling="cycle", seed=42)

    batches = list(sampler)
    assert len(batches) == 10 // p  # 2 batches per epoch

    for batch in batches:
        assert len(batch) == p * k
        batch_labels = [labels[idx] for idx in batch]
        counts = Counter(batch_labels)
        assert len(counts) == p, f"Expected {p} distinct identities, got {len(counts)}"
        for id_val, cnt in counts.items():
            assert cnt == k, f"Identity {id_val} appeared {cnt} times, expected {k}"

def test_pk_batch_sampler_cycle_insufficient():
    """Verifies that 'cycle' policy handles identities with fewer than k samples."""
    # Identity 0 has 1 sample, identity 1 has 4 samples, identity 2 has 4 samples
    labels = [0] + [1] * 4 + [2] * 4
    sampler = PKBatchSampler(labels, p=2, k=3, insufficient_handling="cycle", seed=42)

    batch = next(iter(sampler))
    assert len(batch) == 2 * 3
    batch_labels = [labels[idx] for idx in batch]
    counts = Counter(batch_labels)
    assert len(counts) == 2
    for id_val, cnt in counts.items():
        assert cnt == 3

def test_pk_batch_sampler_raise_insufficient():
    """Verifies that 'raise' policy raises ValueError when samples < k."""
    labels = [0] + [1] * 4
    with pytest.raises(ValueError, match="fewer than 3 samples"):
        PKBatchSampler(labels, p=2, k=3, insufficient_handling="raise")

def test_pk_batch_sampler_skip_insufficient():
    """Verifies that 'skip' policy excludes identities with < k samples."""
    labels = [0] + [1] * 4 + [2] * 4 + [3] * 4
    sampler = PKBatchSampler(labels, p=2, k=3, insufficient_handling="skip")
    assert 0 not in sampler.eligible_identities
    assert len(sampler.eligible_identities) == 3

def test_dataloader_integration():
    """Tests full DataLoader integration with PKBatchSampler on real manifest data."""
    manifest_p = "data/manifests/train_manifest.json"
    dataset = SareeDataset.from_manifest_file(manifest_p, dual_view=True)
    p = 4
    k = 2
    sampler = PKBatchSampler(dataset.design_labels, p=p, k=k, insufficient_handling="cycle", seed=42)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0)

    batch = next(iter(loader))
    assert batch["rgb"].shape == (p * k, 3, 224, 224)
    assert batch["gray"].shape == (p * k, 3, 224, 224)
    assert batch["design_label"].shape == (p * k,)
    assert batch["class_label"].shape == (p * k,)

    # Verify that exactly P distinct design labels appear in the batch
    unique_designs = torch.unique(batch["design_label"])
    assert len(unique_designs) == p

def test_pk_batch_sampler_production_config_p8_k4():
    """
    Verifies production configuration P=8, K=4 (batch size 32):
    - All identities in train dataset have < 4 images (1 or 3 images).
    - Verifies 'cycle' policy successfully forms valid 32-sample batches.
    - Each batch has exactly 8 distinct identities, each with exactly 4 samples.
    """
    manifest_p = "data/manifests/train_manifest.json"
    dataset = SareeDataset.from_manifest_file(manifest_p, dual_view=True)
    p = 8
    k = 4
    sampler = PKBatchSampler(dataset.design_labels, p=p, k=k, insufficient_handling="cycle", seed=42)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0)

    assert sampler.batch_size == 32
    assert len(sampler) == 542 // 8  # 67 batches per epoch

    batch = next(iter(loader))
    assert batch["rgb"].shape == (32, 3, 224, 224)
    assert batch["gray"].shape == (32, 3, 224, 224)
    assert batch["design_label"].shape == (32,)

    # Verify 8 distinct identities with exactly 4 occurrences each
    labels = batch["design_label"].tolist()
    counts = Counter(labels)
    assert len(counts) == 8, f"Expected 8 distinct identities, got {len(counts)}"
    for design_id, cnt in counts.items():
        assert cnt == 4, f"Identity {design_id} expected 4 samples, got {cnt}"
