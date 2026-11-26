"""
Unit tests for Retrieval Indexer, Pairwise Verifier, and Evaluation Metrics.
"""

import pytest
import numpy as np
from retrieval.indexer import FAISSIndexer
from verification.verifier import SareeVerifier
from evaluation.metrics import compute_recall_at_k, compute_map, compute_verification_metrics

def test_faiss_indexer_add_search(tmp_path):
    """Tests FAISS indexer creation, addition, search, serialization, and deserialization."""
    dim = 128
    indexer = FAISSIndexer(embedding_dim=dim, index_type="IndexFlatIP")

    rng = np.random.RandomState(42)
    embs = rng.randn(10, dim).astype(np.float32)
    meta = [{"design_id": f"design_{i}", "class_name": "Banarasi"} for i in range(10)]

    indexer.add(embs, meta)
    assert indexer.total_vectors == 10

    # Query vector is exact duplicate of vector 0
    query = embs[0:1]
    distances, indices, results_meta = indexer.search(query, top_k=3)

    assert indices.shape == (1, 3)
    assert indices[0, 0] == 0  # Nearest neighbor is self
    assert np.isclose(distances[0, 0], 1.0, atol=1e-5)  # Cosine sim with self is 1.0
    assert results_meta[0][0]["design_id"] == "design_0"

    # Save and reload
    save_dir = tmp_path / "faiss_test"
    indexer.save(str(save_dir))

    loaded_indexer = FAISSIndexer.load(str(save_dir))
    assert loaded_indexer.total_vectors == 10
    d2, i2, m2 = loaded_indexer.search(query, top_k=3)
    assert np.allclose(distances, d2)

def test_verifier_calibration_and_verify():
    """Tests verifier cosine similarity, threshold calibration, and verification decisions."""
    verifier = SareeVerifier(default_threshold=0.72)
    dim = 128
    rng = np.random.RandomState(42)

    # 4 designs, 2 samples each = 8 samples
    base_vectors = rng.randn(4, dim).astype(np.float32)
    embs = []
    labels = []
    for i in range(4):
        # sample 1: base + slight noise
        v1 = base_vectors[i] + rng.randn(dim) * 0.05
        # sample 2: base + slight noise
        v2 = base_vectors[i] + rng.randn(dim) * 0.05
        embs.extend([v1, v2])
        labels.extend([f"id_{i}", f"id_{i}"])

    embs = np.array(embs, dtype=np.float32)

    calib = verifier.calibrate(embs, labels)
    assert "eer_threshold" in calib
    assert "best_f1_threshold" in calib
    assert calib["num_positive_pairs"] == 4
    assert calib["mean_positive_sim"] > calib["mean_negative_sim"]

    # Verify same pair
    res_pos = verifier.verify(embs[0], embs[1])
    assert res_pos["is_same_design"] is True
    assert res_pos["similarity"] > 0.8

    # Verify different pair
    res_neg = verifier.verify(embs[0], embs[2])
    assert res_neg["is_same_design"] is False

def test_evaluation_metrics():
    """Tests Recall@K, mAP, and Verification ROC-AUC / EER calculations."""
    query_labels = ["id_0", "id_1", "id_2"]
    retrieved_labels = [
        ["id_0", "id_3", "id_4"],  # Rank 1 hit
        ["id_9", "id_1", "id_5"],  # Rank 2 hit
        ["id_8", "id_7", "id_6"]   # No hit in top 3
    ]

    recall = compute_recall_at_k(query_labels, retrieved_labels, k_vals=(1, 2, 3))
    assert recall["recall@1"] == round(1 / 3, 4)
    assert recall["recall@2"] == round(2 / 3, 4)
    assert recall["recall@3"] == round(2 / 3, 4)

    map_score = compute_map(query_labels, retrieved_labels)
    # Query 0: 1/1 = 1.0; Query 1: 1/2 = 0.5; Query 2: 0.0 -> mean = 1.5 / 3 = 0.5
    assert np.isclose(map_score, 0.5, atol=1e-4)

    # Verification metrics
    y_true = np.array([1, 1, 0, 0])
    y_scores = np.array([0.9, 0.8, 0.2, 0.1])
    verif = compute_verification_metrics(y_true, y_scores)
    assert verif["roc_auc"] == 1.0
    assert verif["eer"] == 0.0
