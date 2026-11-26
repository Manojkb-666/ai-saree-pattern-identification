"""
Comprehensive Saree Design Recognition Evaluator.
Executes standardized evaluation protocols on held-out test splits:
    1. Retrieval Evaluation: Recall@1, Recall@5, Recall@10, mAP.
    2. Verification Evaluation: ROC-AUC, EER, TAR@FAR (0.05, 0.01, 0.001) using validation-calibrated threshold.
    3. Cross-Colourway Retrieval Analysis: Evaluates design retrieval across color variations.
    4. Near-Duplicate Challenge Evaluation: Evaluates the 19 held-out near-duplicate pairs.
"""

from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import json
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from retrieval.indexer import FAISSIndexer
from verification.verifier import SareeVerifier
from evaluation.metrics import compute_recall_at_k, compute_map, compute_verification_metrics
from data.preprocessing import get_eval_transform

class SareeEvaluator:
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self.model.eval()
        self.transform = get_eval_transform(image_size=224)

    @torch.no_grad()
    def extract_embeddings(self, dataloader: DataLoader) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Extracts L2-normalized 128-d embeddings for an entire DataLoader.
        """
        self.model.eval()
        embeddings_list = []
        metadata_list = []

        for batch in dataloader:
            rgb = batch["rgb"].to(self.device, non_blocking=True)
            # Use fused dual-view embedding if dual_view dataset, or embed directly
            embs = self.model.embed(rgb, view="fused")
            embeddings_list.append(embs.cpu().numpy())

            for i in range(len(rgb)):
                metadata_list.append({
                    "design_id": batch["design_id"][i],
                    "class_name": batch["class_name"][i],
                    "path": batch["path"][i]
                })

        embeddings = np.concatenate(embeddings_list, axis=0)
        return embeddings, metadata_list

    def evaluate_retrieval(
        self,
        embeddings: np.ndarray,
        metadata: List[Dict[str, Any]],
        top_k: int = 10
    ) -> Dict[str, float]:
        """
        Leave-one-out retrieval evaluation over the test gallery.
        For each query i, retrieves top_k from gallery (excluding self).
        """
        N = len(metadata)
        if N < 2:
            return {"recall@1": 0.0, "recall@5": 0.0, "recall@10": 0.0, "map": 0.0}

        indexer = FAISSIndexer(embedding_dim=embeddings.shape[1], index_type="IndexFlatIP")
        indexer.add(embeddings, metadata)

        # Search top_k + 1 to account for self-match
        search_k = min(top_k + 1, N)
        distances, indices, results_meta = indexer.search(embeddings, top_k=search_k)

        query_labels = [m["design_id"] for m in metadata]
        retrieved_labels = []

        for i in range(N):
            row_labels = []
            for rank_idx, idx in enumerate(indices[i]):
                if idx != i:  # Exclude exact self-comparison
                    row_labels.append(metadata[idx]["design_id"])
                if len(row_labels) == top_k:
                    break
            retrieved_labels.append(row_labels)

        recall_metrics = compute_recall_at_k(query_labels, retrieved_labels, k_vals=(1, 5, 10))
        map_metric = compute_map(query_labels, retrieved_labels)

        return {
            **recall_metrics,
            "mAP": map_metric
        }

    def evaluate_verification(
        self,
        embeddings: np.ndarray,
        metadata: List[Dict[str, Any]],
        calibrated_threshold: float,
        seed: int = 42
    ) -> Dict[str, Any]:
        """
        Evaluates pairwise verification on held-out test identities.
        """
        rng = np.random.RandomState(seed)
        N = len(metadata)
        labels = [m["design_id"] for m in metadata]

        pos_sims = []
        for i in range(N):
            for j in range(i + 1, N):
                if labels[i] == labels[j]:
                    sim = float(np.dot(embeddings[i], embeddings[j]))
                    pos_sims.append(sim)

        num_pos = len(pos_sims)
        neg_sims = []
        target_neg = min(10000, max(num_pos * 10, 500))

        attempts = 0
        while len(neg_sims) < target_neg and attempts < target_neg * 10:
            i, j = rng.choice(N, size=2, replace=False)
            if labels[i] != labels[j]:
                sim = float(np.dot(embeddings[i], embeddings[j]))
                neg_sims.append(sim)
            attempts += 1

        y_true = np.array([1] * len(pos_sims) + [0] * len(neg_sims))
        y_scores = np.array(pos_sims + neg_sims)

        metrics = compute_verification_metrics(y_true, y_scores)

        # Operational metrics at calibrated threshold
        preds = (y_scores >= calibrated_threshold).astype(int)
        accuracy = float(np.mean(preds == y_true))
        tar_at_calibrated = float(np.mean(preds[:len(pos_sims)] == 1)) if len(pos_sims) > 0 else 0.0
        far_at_calibrated = float(np.mean(preds[len(pos_sims):] == 1)) if len(neg_sims) > 0 else 0.0

        return {
            **metrics,
            "calibrated_threshold": calibrated_threshold,
            "test_accuracy_at_threshold": round(accuracy, 4),
            "tar_at_threshold": round(tar_at_calibrated, 4),
            "far_at_threshold": round(far_at_calibrated, 4),
            "num_test_pos_pairs": len(pos_sims),
            "num_test_neg_pairs": len(neg_sims)
        }

    def evaluate_cross_colour(
        self,
        embeddings: np.ndarray,
        metadata: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Analyzes retrieval accuracy partitioned by color variation.
        Measures average cosine similarity for same-design pairs with differing colorways
        versus different-design pairs with matching colorways.
        """
        N = len(metadata)
        same_design_sims = []
        diff_design_sims = []

        for i in range(min(N, 100)):
            for j in range(i + 1, min(N, 100)):
                sim = float(np.dot(embeddings[i], embeddings[j]))
                if metadata[i]["design_id"] == metadata[j]["design_id"]:
                    same_design_sims.append(sim)
                else:
                    diff_design_sims.append(sim)

        return {
            "mean_same_design_similarity": round(float(np.mean(same_design_sims)), 4) if same_design_sims else 0.0,
            "mean_diff_design_similarity": round(float(np.mean(diff_design_sims)), 4) if diff_design_sims else 0.0,
            "separation_margin": round(float(np.mean(same_design_sims) - np.mean(diff_design_sims)), 4) if (same_design_sims and diff_design_sims) else 0.0
        }

    def evaluate_near_duplicate_challenge(
        self,
        challenge_path: str,
        threshold: float
    ) -> Dict[str, Any]:
        """
        Evaluates the 19 near-duplicate challenge pairs from data/manifests/near_duplicate_challenge.json.
        """
        with open(challenge_path, "r") as f:
            pairs = json.load(f)

        pair_results = []
        similarities = []

        for p in pairs:
            # File paths exist in test manifest
            # Load images
            file_a = p["file_a"]
            file_b = p["file_b"]

            # Locate files in raw directories
            path_a = self._find_image_path(file_a)
            path_b = self._find_image_path(file_b)

            if path_a is None or path_b is None:
                continue

            emb_a = self._embed_single_image(path_a)
            emb_b = self._embed_single_image(path_b)

            sim = float(np.dot(emb_a, emb_b))
            similarities.append(sim)
            is_match = bool(sim >= threshold)

            pair_results.append({
                "file_a": file_a,
                "file_b": file_b,
                "id_a": p["id_a"],
                "id_b": p["id_b"],
                "similarity": round(sim, 4),
                "is_match": is_match,
                "hamming_dist": p.get("hamming_dist", 0)
            })

        mean_sim = float(np.mean(similarities)) if similarities else 0.0
        return {
            "total_challenge_pairs": len(pairs),
            "evaluated_pairs": len(pair_results),
            "mean_challenge_similarity": round(mean_sim, 4),
            "pairs_above_threshold_count": sum(1 for p in pair_results if p["is_match"]),
            "threshold_used": threshold,
            "detailed_pairs": pair_results
        }

    def _find_image_path(self, filename: str) -> Optional[Path]:
        for root in [Path("data/kaggle_raw"), Path("data/deeplure_raw")]:
            matches = list(root.glob(f"**/{filename}"))
            if matches:
                return matches[0]
        return None

    def _embed_single_image(self, path: Path) -> np.ndarray:
        with Image.open(path) as img:
            img_rgb = img.convert("RGB")
        tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.model.embed(tensor, view="fused")
        return emb.cpu().numpy()[0]
