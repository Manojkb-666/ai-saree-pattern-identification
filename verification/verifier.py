"""
Pairwise Saree Design Verification and Threshold Calibration.
Computes cosine similarity between 128-dimensional design embeddings and classifies pairs
as same-design vs different-design using a threshold calibrated strictly on validation data.
"""

from typing import Tuple, Dict, Any, Optional, List
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve, f1_score

class SareeVerifier:
    def __init__(self, default_threshold: float = 0.72):
        self.default_threshold = default_threshold
        self.calibrated_threshold = default_threshold
        self.calibration_metrics: Dict[str, Any] = {}

    @staticmethod
    def compute_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Computes cosine similarity between two 128-d vectors.
        For unit vectors, inner product u . v equals cosine similarity in [-1, 1].
        """
        u = emb1 / (np.linalg.norm(emb1) + 1e-12)
        v = emb2 / (np.linalg.norm(emb2) + 1e-12)
        sim = float(np.dot(u, v))
        return max(-1.0, min(1.0, sim))

    def calibrate(
        self,
        embeddings: np.ndarray,
        design_labels: List[str],
        max_negative_pairs: int = 10000,
        seed: int = 42
    ) -> Dict[str, Any]:
        """
        Calibrates optimal decision threshold on validation data.
        Finds:
            1. Equal Error Rate (EER) threshold (where FAR == FRR).
            2. Best F1-score threshold.
        
        Args:
            embeddings: Float32 array (N, 128) of validation embeddings.
            design_labels: List of N ground truth design identity strings.
            max_negative_pairs: Upper limit on sampled negative pairs to prevent O(N^2) memory explosion.
            seed: RNG seed for reproducible pair sampling.
        """
        rng = np.random.RandomState(seed)
        N = len(design_labels)

        # 1. Generate positive pairs (same design)
        pos_sims = []
        for i in range(N):
            for j in range(i + 1, N):
                if design_labels[i] == design_labels[j]:
                    sim = self.compute_similarity(embeddings[i], embeddings[j])
                    pos_sims.append(sim)

        if len(pos_sims) == 0:
            raise ValueError("No positive pairs found in validation set for calibration.")

        # 2. Sample negative pairs (different design)
        neg_sims = []
        num_pos = len(pos_sims)
        target_neg = min(max_negative_pairs, num_pos * 10)  # 1:10 ratio for realism

        attempts = 0
        while len(neg_sims) < target_neg and attempts < target_neg * 10:
            i, j = rng.choice(N, size=2, replace=False)
            if design_labels[i] != design_labels[j]:
                sim = self.compute_similarity(embeddings[i], embeddings[j])
                neg_sims.append(sim)
            attempts += 1

        y_true = np.array([1] * len(pos_sims) + [0] * len(neg_sims))
        y_scores = np.array(pos_sims + neg_sims)

        # 3. Compute ROC curve and find EER
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        fnr = 1.0 - tpr
        eer_idx = np.nanargmin(np.abs(fpr - fnr))
        eer_threshold = float(thresholds[eer_idx])
        eer_val = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)

        # 4. Compute best F1 threshold
        precisions, recalls, pr_thresholds = precision_recall_curve(y_true, y_scores)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-12)
        best_f1_idx = np.nanargmax(f1_scores)
        best_f1_threshold = float(pr_thresholds[min(best_f1_idx, len(pr_thresholds) - 1)])
        best_f1_val = float(f1_scores[best_f1_idx])

        self.calibrated_threshold = eer_threshold
        self.calibration_metrics = {
            "eer_threshold": round(eer_threshold, 4),
            "eer_value": round(eer_val, 4),
            "best_f1_threshold": round(best_f1_threshold, 4),
            "best_f1_value": round(best_f1_val, 4),
            "num_positive_pairs": len(pos_sims),
            "num_negative_pairs": len(neg_sims),
            "mean_positive_sim": round(float(np.mean(pos_sims)), 4),
            "mean_negative_sim": round(float(np.mean(neg_sims)), 4)
        }

        return self.calibration_metrics

    def verify(
        self,
        emb1: np.ndarray,
        emb2: np.ndarray,
        threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Verifies if two saree embeddings belong to the same design identity.
        """
        thresh = threshold if threshold is not None else self.calibrated_threshold
        sim = self.compute_similarity(emb1, emb2)
        is_same = bool(sim >= thresh)
        confidence = float(min(1.0, max(0.0, (sim + 1.0) / 2.0)))

        return {
            "is_same_design": is_same,
            "similarity": round(sim, 4),
            "threshold": round(thresh, 4),
            "confidence": round(confidence, 4)
        }
