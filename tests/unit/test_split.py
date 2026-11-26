import pytest
import json
from pathlib import Path
from collections import defaultdict

@pytest.fixture
def manifest_stats():
    manifest_dir = Path("data/manifests")
    stats_p = manifest_dir / "split_stats.json"
    assert stats_p.exists(), "split_stats.json must exist"
    with open(stats_p, "r") as f:
        return json.load(f)

@pytest.fixture
def split_manifests():
    manifest_dir = Path("data/manifests")
    manifests = {}
    for split in ["train", "val", "test"]:
        p = manifest_dir / f"{split}_manifest.json"
        assert p.exists(), f"{split}_manifest.json must exist"
        with open(p, "r") as f:
            manifests[split] = json.load(f)
    return manifests

def test_split_manifests_disjoint_identities(split_manifests):
    """Verifies strict zero-leakage: no design identity crosses splits."""
    train_ids = {r["design_id"] for r in split_manifests["train"]}
    val_ids = {r["design_id"] for r in split_manifests["val"]}
    test_ids = {r["design_id"] for r in split_manifests["test"]}

    assert len(train_ids.intersection(val_ids)) == 0, "Train and Val share design identities!"
    assert len(train_ids.intersection(test_ids)) == 0, "Train and Test share design identities!"
    assert len(val_ids.intersection(test_ids)) == 0, "Val and Test share design identities!"

def test_split_manifests_no_exact_duplicates(split_manifests):
    """Verifies that no exact SHA-256 duplicate content crosses splits."""
    sha_map = defaultdict(set)
    for split, recs in split_manifests.items():
        for r in recs:
            sha_map[r["sha256"]].add(split)

    cross_split_dups = {sha: splits for sha, splits in sha_map.items() if len(splits) > 1}
    assert len(cross_split_dups) == 0, f"Found exact duplicates across splits: {cross_split_dups}"

def test_split_ratios(manifest_stats):
    """Verifies that the design partition closely approximates 70/15/15."""
    tot = manifest_stats["total_unique_designs"]
    train_pct = manifest_stats["split_designs"]["train"] / tot
    val_pct = manifest_stats["split_designs"]["val"] / tot
    test_pct = manifest_stats["split_designs"]["test"] / tot

    assert 0.65 <= train_pct <= 0.75, f"Train ratio {train_pct:.2f} out of expected bounds"
    assert 0.10 <= val_pct <= 0.20, f"Val ratio {val_pct:.2f} out of expected bounds"
    assert 0.10 <= test_pct <= 0.20, f"Test ratio {test_pct:.2f} out of expected bounds"
