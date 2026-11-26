"""
Evaluation Script for Saree Design Recognition.
Evaluates the trained model checkpoint on held-out Test split and Near-Duplicate Challenge set:
    - Calibrates verification threshold strictly on Validation data (EER / Best F1).
    - Measures Recall@1, Recall@5, Recall@10, mAP on Test split.
    - Measures Verification ROC-AUC, EER, TAR@FAR on Test pairs.
    - Evaluates Cross-Colourway retrieval performance.
    - Evaluates 19 Near-Duplicate challenge pairs.
    - Builds and serializes FAISS gallery index for inference.
"""

import sys
import json
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader

from config.schema import AppConfig
from data.dataset import SareeDataset
from data.preprocessing import get_eval_transform
from models.registry import build_model
from training.checkpoint import load_checkpoint
from verification.verifier import SareeVerifier
from evaluation.evaluator import SareeEvaluator
from retrieval.indexer import FAISSIndexer

def evaluate_pipeline(
    config_path: str = "config/default.yaml",
    checkpoint_path: str = "checkpoints/best_checkpoint.pt"
):
    print("=" * 60)
    print("STARTING COMPREHENSIVE EVALUATION ON HELD-OUT TEST SPLIT")
    print("=" * 60)

    # 1. Load Config
    with open(config_path, "r") as f:
        cfg_dict = yaml.safe_load(f)
    config = AppConfig(**cfg_dict)

    device = torch.device(
        "mps" if (config.device == "mps" and torch.backends.mps.is_available()) else "cpu"
    )
    print(f"Evaluation Device: {device}")

    # 2. Load Checkpoint
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        # Fallback to smoke_test latest checkpoint if best_checkpoint does not exist yet
        fallback = Path("checkpoints/smoke_test/latest_checkpoint.pt")
        if fallback.exists():
            print(f"Warning: {ckpt_file} not found. Falling back to smoke test checkpoint: {fallback}")
            ckpt_file = fallback
        else:
            raise FileNotFoundError(f"Checkpoint not found at {ckpt_file}")

    # Load train manifest to get class_to_idx
    train_manifest = json.load(open("data/manifests/train_manifest.json"))
    val_manifest = json.load(open("data/manifests/val_manifest.json"))
    test_manifest = json.load(open("data/manifests/test_manifest.json"))

    num_classes = len(set(r["class_name"] for r in train_manifest))
    model = build_model(config, num_classes=num_classes).to(device)

    print(f"Loading weights from: {ckpt_file}")
    ckpt_meta = load_checkpoint(str(ckpt_file), model=model, device=device)
    print(f"Loaded checkpoint from Epoch {ckpt_meta.get('epoch', 0) + 1}, Val Loss: {ckpt_meta.get('val_loss', 0.0):.4f}")

    evaluator = SareeEvaluator(model=model, device=device)
    verifier = SareeVerifier()

    # 3. Calibrate Verification Threshold on Validation Data ONLY
    print("\n--- Step 1: Calibrating Verification Threshold on Validation Split ---")
    val_dataset = SareeDataset(
        manifest=val_manifest,
        transform=get_eval_transform(image_size=config.data.image_size),
        dual_view=False
    )
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    val_embs, val_meta = evaluator.extract_embeddings(val_loader)
    val_labels = [m["design_id"] for m in val_meta]

    calib_results = verifier.calibrate(val_embs, val_labels)
    calibrated_threshold = calib_results["eer_threshold"]
    print(f"Validation Calibrated EER Threshold: {calibrated_threshold:.4f} (EER: {calib_results['eer_value']:.4f})")
    print(f"Validation Best F1 Threshold:        {calib_results['best_f1_threshold']:.4f} (F1: {calib_results['best_f1_value']:.4f})")

    # 4. Extract Test Embeddings
    print("\n--- Step 2: Extracting Embeddings for Held-Out Test Split ---")
    test_dataset = SareeDataset(
        manifest=test_manifest,
        transform=get_eval_transform(image_size=config.data.image_size),
        dual_view=False
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    test_embs, test_meta = evaluator.extract_embeddings(test_loader)
    print(f"Extracted {len(test_embs)} test embeddings across {len(set(m['design_id'] for m in test_meta))} designs.")

    # 5. Evaluate Retrieval (Recall@K, mAP)
    print("\n--- Step 3: Evaluating Retrieval Performance (Leave-One-Out) ---")
    retrieval_metrics = evaluator.evaluate_retrieval(test_embs, test_meta, top_k=10)
    print(f"Recall@1:  {retrieval_metrics['recall@1'] * 100:.2f}%")
    print(f"Recall@5:  {retrieval_metrics['recall@5'] * 100:.2f}%")
    print(f"Recall@10: {retrieval_metrics['recall@10'] * 100:.2f}%")
    print(f"mAP:       {retrieval_metrics['mAP'] * 100:.2f}%")

    # 6. Evaluate Verification on Test Data
    print("\n--- Step 4: Evaluating Pairwise Verification on Held-Out Test Split ---")
    verif_metrics = evaluator.evaluate_verification(
        test_embs,
        test_meta,
        calibrated_threshold=calibrated_threshold
    )
    print(f"Verification ROC-AUC:                {verif_metrics['roc_auc']:.4f}")
    print(f"Test Equal Error Rate (EER):         {verif_metrics['eer'] * 100:.2f}%")
    print(f"Test Accuracy at Calibrated Thresh:  {verif_metrics['test_accuracy_at_threshold'] * 100:.2f}%")
    print(f"TAR @ FAR=0.05:                      {verif_metrics['tar@far_0.05'] * 100:.2f}%")
    print(f"TAR @ FAR=0.01:                      {verif_metrics['tar@far_0.01'] * 100:.2f}%")
    print(f"TAR @ FAR=0.001:                     {verif_metrics['tar@far_0.001'] * 100:.2f}%")

    # 7. Evaluate Cross-Colourway Retrieval
    print("\n--- Step 5: Evaluating Cross-Colourway Separation ---")
    cross_color_metrics = evaluator.evaluate_cross_colour(test_embs, test_meta)
    print(f"Mean Same-Design Similarity:         {cross_color_metrics['mean_same_design_similarity']:.4f}")
    print(f"Mean Different-Design Similarity:    {cross_color_metrics['mean_diff_design_similarity']:.4f}")
    print(f"Separation Margin:                   {cross_color_metrics['separation_margin']:.4f}")

    # 8. Evaluate Near-Duplicate Challenge Set (19 pairs)
    print("\n--- Step 6: Evaluating Near-Duplicate Challenge Set ---")
    challenge_path = "data/manifests/near_duplicate_challenge.json"
    challenge_metrics = evaluator.evaluate_near_duplicate_challenge(
        challenge_path=challenge_path,
        threshold=calibrated_threshold
    )
    print(f"Total Challenge Pairs Evaluated:     {challenge_metrics['evaluated_pairs']} / {challenge_metrics['total_challenge_pairs']}")
    print(f"Mean Challenge Pair Similarity:      {challenge_metrics['mean_challenge_similarity']:.4f}")
    print(f"Pairs Meeting Verification Thresh:   {challenge_metrics['pairs_above_threshold_count']} / {challenge_metrics['evaluated_pairs']}")

    # 9. Build and Serialize FAISS Reference Gallery
    print("\n--- Step 7: Building Production FAISS Reference Gallery ---")
    gallery_dir = Path("checkpoints/faiss_gallery")
    indexer = FAISSIndexer(embedding_dim=test_embs.shape[1], index_type="IndexFlatIP")
    # Gallery includes train and test images for search demo
    full_manifest = json.load(open("data/manifests/full_manifest.json"))
    full_dataset = SareeDataset(
        manifest=full_manifest,
        transform=get_eval_transform(image_size=config.data.image_size),
        dual_view=False
    )
    full_loader = DataLoader(full_dataset, batch_size=32, shuffle=False, num_workers=0)
    full_embs, full_meta = evaluator.extract_embeddings(full_loader)

    indexer.add(full_embs, full_meta)
    indexer.save(str(gallery_dir))
    print(f"FAISS Gallery built with {indexer.total_vectors} indexed saree images at {gallery_dir}")

    # 10. Assemble and Save Complete Evaluation Report
    full_report = {
        "checkpoint_evaluated": str(ckpt_file),
        "device": str(device),
        "calibration": calib_results,
        "retrieval": retrieval_metrics,
        "verification": verif_metrics,
        "cross_colour": cross_color_metrics,
        "near_duplicate_challenge": challenge_metrics,
        "gallery_size": indexer.total_vectors
    }

    out_file = Path("data/evaluation_report.json")
    with open(out_file, "w") as f:
        json.dump(full_report, f, indent=2)

    print(f"\nEvaluation Complete! Full report saved to: {out_file}")
    return full_report

if __name__ == "__main__":
    evaluate_pipeline()
