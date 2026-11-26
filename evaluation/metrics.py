"""
Metric Learning and Retrieval Evaluation Metrics for Saree Design Recognition.
Calculates:
    - Recall@K (K=1, 5, 10)
    - Mean Average Precision (mAP)
    - Verification ROC-AUC
    - Equal Error Rate (EER)
    - True Accept Rate (TAR) at specific False Accept Rates (FAR = 0.05, 0.01, 0.001)
"""

from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

def compute_recall_at_k(
    query_labels: List[str],
    retrieved_labels: List[List[str]],
    k_vals: Tuple[int, ...] = (1, 5, 10)
) -> Dict[str, float]:
    """
    Computes Recall@K: percentage of queries for which at least one relevant item
    appears in the top K retrieved results.
    """
    Q = len(query_labels)
    if Q == 0:
        return {f"recall@{k}": 0.0 for k in k_vals}

    results = {}
    for k in k_vals:
        hits = 0
        for q_lbl, ret_list in zip(query_labels, retrieved_labels):
            top_k = ret_list[:k]
            if q_lbl in top_k:
                hits += 1
        results[f"recall@{k}"] = round(hits / float(Q), 4)

    return results

def compute_map(
    query_labels: List[str],
    retrieved_labels: List[List[str]]
) -> float:
    """
    Computes Mean Average Precision (mAP) over all queries.
    """
    Q = len(query_labels)
    if Q == 0:
        return 0.0

    ap_sum = 0.0
    for q_lbl, ret_list in zip(query_labels, retrieved_labels):
        hits = 0
        sum_precisions = 0.0
        for rank, item_lbl in enumerate(ret_list, start=1):
            if item_lbl == q_lbl:
                hits += 1
                sum_precisions += hits / float(rank)
        
        # Total relevant items in the retrieved list (or at least 1 hit)
        if hits > 0:
            ap_sum += sum_precisions / float(hits)

    return round(ap_sum / float(Q), 4)

def compute_verification_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    target_fars: Tuple[float, ...] = (0.05, 0.01, 0.001)
) -> Dict[str, float]:
    """
    Computes ROC-AUC, EER, and TAR@FAR at designated operational FAR points.
    """
    if len(np.unique(y_true)) < 2:
        return {
            "roc_auc": 0.0,
            "eer": 1.0,
            **{f"tar@far_{far}": 0.0 for far in target_fars}
        }

    auc = roc_auc_score(y_true, y_scores)
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr

    # EER: point where FPR ≈ FNR
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)

    # TAR at specific FAR operating points
    tar_at_far = {}
    for target_far in target_fars:
        # Find index where FPR <= target_far
        indices = np.where(fpr <= target_far)[0]
        if len(indices) > 0:
            best_idx = indices[-1]  # Highest FPR <= target_far
            tar_val = float(tpr[best_idx])
        else:
            tar_val = 0.0
        tar_at_far[f"tar@far_{target_far}"] = round(tar_val, 4)

    return {
        "roc_auc": round(float(auc), 4),
        "eer": round(eer, 4),
        **tar_at_far
    }
