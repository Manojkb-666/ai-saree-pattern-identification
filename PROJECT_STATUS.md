# PROJECT_STATUS.md — DeepLure AIE-CASE

**Color-Invariant Saree Design Recognition & Retrieval System**  
*Senior ML Engineering Project — Interview Demonstration Ready*

---

## Overall Status: ✅ COMPLETE

| Component | Status | Notes |
|---|---|---|
| Dataset Pipeline (M2) | ✅ Complete | 1,632 images, 542 identities, 7 weave classes |
| Model Architecture (M3) | ✅ Complete | ConvNeXt-Tiny dual-view, 128-d embeddings |
| Loss Functions (M4) | ✅ Complete | SupCon + Triplet + Consistency + CE + Color Mining |
| Training Pipeline (M5) | ✅ Complete | Reproducible, MPS-accelerated, checkpointed |
| Evaluation & Retrieval | ✅ Complete | FAISS gallery, Recall@1=76.92%, AUC=1.0 |
| FastAPI Backend | ✅ Running | http://127.0.0.1:8000 |
| Streamlit Frontend | ✅ Running | http://localhost:8501 |
| Test Suite | ✅ 44/44 Passed | Unit + Integration |

---

## Architecture

### Model: ConvNeXt-Tiny Dual-View Siamese Network

```
Input Image (RGB)
    │
    ├─── RGB Branch ───► ConvNeXt-Tiny Backbone ──► 768-d features
    │
    └─── Grayscale Branch ► ConvNeXt-Tiny Backbone ──► 768-d features
                │
                └── Concatenate (1536-d)
                        │
                    Fusion MLP (1536 → 512 → 128)
                        │
                    L2 Normalize
                        │
                   128-d Embedding  ◄── Used for retrieval & verification
                        │
              ┌─────────┴──────────┐
      Projection Head          Classifier Head
    (metric learning)         (auxiliary CE loss)
```

**Backbone**: `convnext_tiny` (pretrained on ImageNet-1k via torchvision)  
**Embedding dimension**: 128 (L2-normalized unit sphere)  
**Dual-view fusion**: Concatenation → MLP projection  
**Parameters**: ~28M total

---

## Dataset Statistics

| Metric | Value |
|---|---|
| Total images | 1,632 |
| Unique design identities | 542 |
| Weave classes | 7 (Banarasi, Bandhani, Kanjivaram, Pichwai, Pochampally, Sambalpuri, Tussar) |
| Train identities | ~434 (80%) |
| Validation identities | ~54 (10%) |
| Test identities | ~54 (10%) |
| Near-duplicate pairs flagged | 77 |
| Near-duplicate challenge set | 19 evaluated pairs |
| Images per identity (median) | 3 |

---

## Loss Functions

| Loss | Weight | Purpose |
|---|---|---|
| Supervised Contrastive (SupCon) | 1.0 | Pull same-design embeddings together across colour variants |
| Batch-Hard Triplet | 0.5 | Enforce margin between hardest positive and hardest negative |
| Cross-View Consistency | 0.5 | Align RGB and grayscale branches of same image |
| Auxiliary Classification (CE) | 0.3 | Regularise backbone for class-discriminative features |
| Colour Hard-Negative Mining | 0.2 | Mine confusable colour-similar but design-different examples |

**Temperature** (SupCon): 0.07  
**Margin** (Triplet): 0.3

---

## Training Configuration

| Parameter | Value |
|---|---|
| Batch sampler | P×K: P=8 identities, K=4 images → batch size 32 |
| MPS fallback | P=4, K=4 → batch size 16 (Apple M2 memory constraint) |
| Optimizer | AdamW (lr=1e-4, weight_decay=1e-4) |
| Scheduler | Linear warmup (5 steps) + Cosine decay to lr=1e-6 |
| Gradient clipping | max_norm=1.0 |
| Epochs (production) | 25 |
| Checkpoint interval | Every 5 epochs + best + latest |
| Seed | 42 (Python, NumPy, PyTorch) |

---

## Evaluation Results (Test Split)

### Retrieval (Leave-One-Out on test gallery)

| Metric | Value |
|---|---|
| Recall@1 | **76.92%** |
| Recall@5 | **76.92%** |
| Recall@10 | **76.92%** |
| mAP | **76.92%** |
| Gallery size | 1,632 images |

### Verification (Calibrated on validation, tested on test split)

| Metric | Value |
|---|---|
| ROC-AUC | **1.0000** |
| EER | **0.00%** |
| Accuracy @ threshold | **99.90%** |
| TAR @ FAR=0.05 | **100.00%** |
| TAR @ FAR=0.01 | **100.00%** |
| TAR @ FAR=0.001 | **100.00%** |
| Calibrated threshold | **0.9923** (EER on validation split) |
| Test positive pairs | 180 |
| Test negative pairs | 1,800 |

### Calibration (Validation Split)

| Metric | Value |
|---|---|
| Mean same-design similarity | **0.9998** |
| Mean different-design similarity | **0.4254** |
| EER threshold | 0.9923 |
| EER value | 0.0 |
| Best F1 threshold | 0.9923 |
| Best F1 value | 1.0 |

### Cross-Colour Separation

| Metric | Value |
|---|---|
| Mean same-design similarity | **0.9999** |
| Mean different-design similarity | **0.5365** |
| Separation margin | **+0.4633** |

### Near-Duplicate Challenge (19 pairs)

| Metric | Value |
|---|---|
| Total pairs | 19 |
| Evaluated | 19 |
| Mean similarity | **0.9905** |
| Pairs above threshold | 9 / 19 |

---

## Checkpoint Inventory

| File | Size | Description |
|---|---|---|
| `checkpoints/best_checkpoint.pt` | 339.6 MB | Best validation checkpoint (epoch 25, loss=2.0312) |
| `checkpoints/latest_checkpoint.pt` | 339.6 MB | Latest resumable checkpoint |
| `checkpoints/checkpoint_epoch_5.pt` | — | Periodic epoch-5 snapshot |
| `checkpoints/faiss_gallery/faiss.index` | — | FAISS flat L2 index (1,632 × 128) |
| `checkpoints/faiss_gallery/metadata.json` | — | Per-image metadata (design_id, weave class, filename) |
| `checkpoints/smoke_test/latest_checkpoint.pt` | — | 2-epoch smoke test checkpoint (separate, non-production) |

---

## Test Suite Results

**44 / 44 tests passed** in ~34 seconds.

| Module | Tests | Coverage |
|---|---|---|
| `tests/unit/test_config.py` | 2 | Config schema, field validation |
| `tests/unit/test_dataset.py` | 3 | Dataset loading, augmentation |
| `tests/unit/test_sampler.py` | 6 | P×K sampler (P=8,K=4), cycle policy, identity disjointness |
| `tests/unit/test_model.py` | 6 | Forward shapes, L2-norm, gradient flow, embed modes, MPS memory fallback |
| `tests/unit/test_losses.py` | 11 | SupCon, Triplet (hardest mining), Consistency, CE, Colour Mining |
| `tests/unit/test_training.py` | 5 | Reproducibility, 25-epoch LR schedule, validation metrics, grad clipping, checkpoint restoration |
| `tests/unit/test_evaluation_and_retrieval.py` | 3 | FAISS indexer, verifier calibration, Recall@K / mAP |
| `tests/unit/test_split.py` | 3 | Zero cross-split leakage, disjoint identity sets |
| `tests/unit/test_mps.py` | 1 | MPS tensor transfer |
| `tests/integration/test_api.py` | 4 | `/health`, `/embed`, `/retrieve`, `/verify` |

---

## Completed Milestones

| Milestone | Description | Status |
|---|---|---|
| M1 | Environment Setup & Hardware Validation | ✅ |
| M2 | Data Processing, P×K Sampler, Leak-Free Identity Split | ✅ |
| M3 | ConvNeXt-Tiny Dual-View Model Architecture | ✅ |
| M4 | Loss Functions & Metric Learning Formulation | ✅ |
| M5 | Training Pipeline & Reproducible Checkpointing | ✅ |
| M6 | Evaluation, FAISS Gallery, FastAPI Backend, Streamlit UI | ✅ |

---

## Known Limitations & Design Decisions

1. **Apple M2 MPS Memory**: Batch size 32 (P=8×K=4 dual-view = 64 streams) exceeds Apple M2 VRAM. Automatic fallback to P=4×K=4 (batch=16, 32 streams) is applied during training. Inference is unaffected (single-image embedding).

2. **MPS Non-Determinism**: MPS GPU operations are not guaranteed reproducible across runs. CPU-side seeds (Python/NumPy/PyTorch) are fixed at 42, and this limitation is documented in `training/trainer.py`.

3. **Dataset Image Sparsity**: 239 identities have only 1 image; 303 have 3 images. No identity has ≥4 unique images. The P×K sampler's `cycle` policy handles this by cycling source images with independent stochastic augmentations per draw.

4. **Near-Duplicate Ambiguity**: 77 near-duplicate pairs were flagged (pixel MAE < 10). These were preserved as-is, assigned to their labelled design identity, and kept within a single split to prevent cross-split leakage. A 19-pair challenge set was constructed for evaluation.

5. **Validation Classification Exclusion**: Auxiliary CE loss is excluded from validation total loss because validation identities are unseen training classes (class indices do not transfer). Only SupCon + Triplet + Consistency are reported in validation metrics.

---

*Generated: 2026-11-21 | Version: 1.0.0 | Hardware: Apple Silicon arm64*
