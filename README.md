# 🥻 DeepLure AIE-CASE — Color-Invariant Saree Design Recognition

> **A production-grade metric learning system for recognizing Indian saree weave patterns independently of dyeing palette or color variation.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-orange)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-green)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.36%2B-red)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Installation](#installation)
- [Model Download](#model-download)
- [Quick Start](#quick-start)
- [Training](#training)
- [Evaluation Metrics](#evaluation-metrics)
- [API Reference](#api-reference)
- [Frontend](#frontend)
- [Test Suite](#test-suite)
- [Limitations](#limitations)

---

## Problem Statement

Indian sarees of the same weave design (e.g., Banarasi, Kanjivaram) are manufactured in hundreds of different colorways. Standard image retrieval systems based on color histograms or generic CNN features fail to match a red Banarasi saree with an identical-weave blue Banarasi saree because they treat color as a primary discriminator.

**This system solves that problem** by learning **color-invariant embeddings** that capture structural weave geometry, texture, and motif patterns while remaining insensitive to dyeing variations.

**Core capabilities:**
- 🔍 **Gallery Retrieval** — given a query saree image, rank-order the most similar designs from a 1,632-image reference gallery
- ⚖️ **Pairwise Verification** — determine whether two sarees share the same weave design identity
- 🎨 **Color Invariance** — same-design embeddings cluster tightly regardless of color variant (mean similarity 0.9999)

---

## Architecture

### Dual-View ConvNeXt-Tiny Siamese Network

```
Input Image (224×224 RGB)
        │
        ├─── RGB branch   ──► ConvNeXt-Tiny (shared weights) ──► 768-d features
        │                                                                │
        └─── Grayscale branch ► ConvNeXt-Tiny (shared weights) ──► 768-d features
                                        │                                │
                              ┌─────────┴─────────────────────────────┐
                              │      Shared MLP Projection Head        │
                              │   768 → 512 (BN + GELU + Dropout)     │
                              │        → 128 → L2 Normalize           │
                              └────────────────┬──────────────────────┘
                                               │
                              z_rgb ──────► L2Norm(z_rgb + z_gray) ──► z_fused (128-d)
                              z_gray ────────────────────────────────────────────────►
                                               │
                                    128-d unit sphere embedding
                                    Used for retrieval & verification
                                               │
                              ┌────────────────┴──────────────────────┐
                        Auxiliary CE Head                     (inference only)
                      (train classes only)
```

**Mathematical formulation:**

$$z_{\text{fused}} = \frac{z_{\text{rgb}} + z_{\text{gray}}}{\|z_{\text{rgb}} + z_{\text{gray}}\|_2} \in \mathbb{S}^{127}$$

By sharing encoder weights across both chromatic (RGB) and achromatic (grayscale) views, the network is constrained to represent weave structure independently of color information.

### Model Parameters

| Component | Architecture | Parameters |
|---|---|---|
| Backbone | ConvNeXt-Tiny (ImageNet-1K pretrained) | 27,820,128 |
| Projector | Linear(768→512) + BN + GELU + Linear(512→128) | 459,904 |
| Auxiliary Classifier | Linear(768→5) | 3,845 |
| **Total** | | **~28.3M** |

---

## Multi-Objective Loss

| Loss | Weight | Purpose |
|---|---|---|
| Supervised Contrastive (SupCon) | 1.0 | Pull same-design embeddings together across colorways |
| Batch-Hard Triplet | 0.5 | Enforce margin; hardest positive and hardest negative selection |
| Cross-View Consistency | 0.2 | Align RGB and grayscale branches of the same image |
| Auxiliary Cross-Entropy | 0.3 | Regularize backbone for class-discriminative features (train only) |
| Colour Hard-Negative Mining | 0.1 | Mine colour-similar but design-different examples |

**Temperature** (SupCon): τ = 0.07 | **Margin** (Triplet): α = 0.3

---

## Project Structure

```
ai-saree-pattern-identification/
├── api/                          # FastAPI inference service
│   └── main.py                   # /health, /embed, /retrieve, /verify
├── checkpoints/                  # Model weights & FAISS gallery (not in Git — download below)
│   ├── best_checkpoint.pt        # Best validation checkpoint (~324 MB)
│   └── faiss_gallery/
│       └── metadata.json         # Per-image gallery metadata
├── config/
│   ├── default.yaml              # Full experiment configuration
│   └── schema.py                 # Pydantic config schema
├── data/
│   ├── augmentation.py           # Albumentations augmentation pipeline
│   ├── dataset.py                # PyTorch Dataset with P×K sampler
│   ├── preprocessing.py          # Eval transforms; BT.601 grayscale conversion
│   ├── sampling.py               # Configurable P×K batch sampler
│   ├── split.py                  # Leak-free identity-disjoint train/val/test split
│   └── manifests/                # JSON split manifests (included in Git)
├── docs/
│   └── architecture.md           # Full mathematical specification
├── evaluation/
│   ├── evaluator.py              # Retrieval + verification evaluation pipeline
│   └── metrics.py                # Recall@K, mAP, ROC-AUC, EER
├── frontend/
│   └── app.py                    # Streamlit web UI
├── losses/
│   ├── supcon.py                 # Supervised Contrastive Loss
│   ├── triplet.py                # Batch-Hard Triplet Loss
│   ├── consistency.py            # Cross-View Consistency Loss
│   ├── classification.py         # Auxiliary Cross-Entropy Loss
│   ├── colour_mining.py          # Colour-Based Hard-Negative Mining
│   └── combined.py               # Weighted loss combiner
├── models/
│   ├── backbone.py               # ConvNeXt-Tiny feature extractor
│   ├── dual_view.py              # Dual-view Siamese forward pass
│   ├── projector.py              # MLP projection head
│   └── registry.py               # Model factory
├── retrieval/
│   └── indexer.py                # FAISS indexer (add, search, save, load)
├── scripts/
│   ├── train.py                  # Full 25-epoch production training
│   ├── smoke_test.py             # 2-epoch quick verification (10% data)
│   ├── evaluate.py               # Full evaluation + gallery construction
│   └── inspect_dataset.py        # Dataset statistics and duplicate detection
├── tests/
│   ├── unit/                     # 40 unit tests
│   └── integration/              # 4 API integration tests
├── training/
│   ├── trainer.py                # Training loop with MPS memory fallback
│   ├── scheduler.py              # Linear warmup + cosine decay LR
│   ├── checkpoint.py             # Save / restore / resume
│   ├── reproducibility.py        # Seed management (Python / NumPy / PyTorch)
│   └── memory_tracker.py         # MPS GPU memory monitoring
├── verification/
│   └── verifier.py               # EER threshold calibration + pairwise verify
├── LICENSE
├── README.md
├── requirements.txt
├── pyproject.toml
├── Makefile
├── RUN_PROJECT.md                # Complete startup guide
├── PROJECT_STATUS.md             # Completed milestones & metrics
└── END_TO_END_TEST_REPORT.md     # Full test & evaluation report
```

---

## Dataset

### Sources

| Source | Type | Images |
|---|---|---|
| Kaggle Saree Classification Dataset | Multi-class labeled | ~1,500 |
| DeepLure Handloom Dataset | Unlabeled handloom | ~200 |

### Statistics After Processing

| Metric | Value |
|---|---|
| Total images | 1,632 |
| Unique design identities | 542 |
| Weave classes | 7 (Banarasi, Bandhani, Kanjivaram, Pichwai, Pochampally, Sambalpuri, Tussar) |
| Train identities | ~434 (80%) |
| Validation identities | ~54 (10%) |
| Test identities | ~54 (10%) |
| Near-duplicate pairs flagged | 77 |

Splits are **identity-disjoint**: no design appears in more than one split.

> **Raw images are not included** in this repository due to size (~130 MB). Place your dataset under `data/kaggle_raw/` and `data/deeplure_raw/` following the directory layout in the manifests.

---

## Installation

### Requirements

- Python ≥ 3.10
- macOS Apple Silicon (M1/M2/M3/M4) **or** Linux with CUDA GPU
- ~2 GB disk space for dependencies + ~350 MB for the model checkpoint

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/Manojkb-666/ai-saree-pattern-identification.git
cd ai-saree-pattern-identification

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate       # macOS / Linux
# venv\Scripts\activate        # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify setup
python3 -c "import torch; print('PyTorch:', torch.__version__)"
python3 -c "import torch; print('MPS:', torch.backends.mps.is_available())"
python3 -c "import faiss; print('FAISS:', faiss.__version__)"
```

---

## Model Download

> The trained model checkpoint (`best_checkpoint.pt`, ~324 MB) and the pre-built FAISS gallery index are hosted separately due to file size.

### Download from Hugging Face Hub

```bash
# Install the HuggingFace Hub CLI
pip install huggingface_hub

# Download the checkpoint
python3 - <<'EOF'
from huggingface_hub import hf_hub_download
import shutil, os

# Download checkpoint
ckpt = hf_hub_download(
    repo_id="Manojkb-666/ai-saree-pattern-identification",
    filename="best_checkpoint.pt"
)
os.makedirs("checkpoints", exist_ok=True)
shutil.copy(ckpt, "checkpoints/best_checkpoint.pt")
print("Checkpoint saved to checkpoints/best_checkpoint.pt")

# Download FAISS index
idx = hf_hub_download(
    repo_id="Manojkb-666/ai-saree-pattern-identification",
    filename="faiss.index"
)
os.makedirs("checkpoints/faiss_gallery", exist_ok=True)
shutil.copy(idx, "checkpoints/faiss_gallery/faiss.index")
print("FAISS index saved to checkpoints/faiss_gallery/faiss.index")
EOF
```

> **Note:** The Hugging Face model repository will be published at:
> `https://huggingface.co/Manojkb-666/ai-saree-pattern-identification`
> *(Upload checkpoint with `huggingface-cli upload` after creating the repo — see [Checkpoint Hosting](#checkpoint-hosting) below)*

### Rebuild from Scratch (if you retrain)

```bash
# After training, rebuild the FAISS gallery index
python3 scripts/evaluate.py
```

---

## Quick Start

### Terminal 1 — FastAPI Backend

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Wait for: `INFO: Application startup complete.`

### Terminal 2 — Streamlit Frontend

```bash
streamlit run frontend/app.py --server.port 8501
```

Open **http://localhost:8501** in your browser.

---

## Training

### Smoke Test (2 epochs, 10% of data)

```bash
python3 scripts/smoke_test.py
```

Output: `data/smoke_test_report.json`

### Full Production Training (25 epochs)

```bash
python3 scripts/train.py
```

**Training Configuration** (`config/default.yaml`):

| Parameter | Value |
|---|---|
| Backbone | ConvNeXt-Tiny (ImageNet-1K pretrained) |
| Batch sampler | P=8 identities × K=4 images = batch size 32 |
| MPS fallback | P=4 × K=4 = batch size 16 (Apple M2 memory limit) |
| Optimizer | AdamW (lr=1e-4, weight_decay=0.01) |
| Scheduler | Linear warmup (3 epochs) → cosine decay to 1e-6 |
| Gradient clipping | max_norm=1.0 |
| Epochs | 25 |
| Seed | 42 |

### Resume Training

```bash
python3 scripts/train.py --resume checkpoints/latest_checkpoint.pt
```

---

## Evaluation Metrics

```bash
python3 scripts/evaluate.py
```

Results saved to `data/evaluation_report.json`.

### Measured Results (Held-Out Test Split)

#### Retrieval (Leave-One-Out on 1,632-image gallery)

| Metric | Score |
|---|---|
| Recall@1 | **76.92%** |
| Recall@5 | **76.92%** |
| Recall@10 | **76.92%** |
| mAP | **76.92%** |

#### Verification (threshold calibrated on validation, evaluated on test)

| Metric | Score |
|---|---|
| ROC-AUC | **1.0000** |
| Equal Error Rate (EER) | **0.00%** |
| Verification Accuracy | **99.90%** |
| TAR @ FAR=0.01 | **100.00%** |
| Calibrated EER Threshold | **0.9923** |

#### Color-Invariance Separation Margin

| Metric | Value |
|---|---|
| Mean same-design similarity | 0.9999 |
| Mean different-design similarity | 0.5365 |
| **Separation margin** | **+0.4633** |

---

## API Reference

Base URL: `http://127.0.0.1:8000`  
Interactive docs: `http://127.0.0.1:8000/docs`

### `GET /api/v1/health`

```bash
curl http://127.0.0.1:8000/api/v1/health
```

```json
{
  "status": "healthy",
  "device": "mps",
  "gallery_indexed_images": 1632,
  "calibrated_threshold": 0.9923,
  "model": "convnext_tiny_dual_view"
}
```

### `POST /api/v1/embed` — 128-d embedding

```bash
curl -X POST http://127.0.0.1:8000/api/v1/embed -F "file=@saree.jpg"
```

```json
{ "embedding": [0.082, -0.043, ...], "embedding_dim": 128, "l2_norm": 1.0 }
```

### `POST /api/v1/retrieve` — Top-K gallery search

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/retrieve?top_k=5" -F "file=@saree.jpg"
```

```json
{
  "matches": [
    { "rank": 1, "similarity": 0.9947, "design_id": "Banarasi/image16", "weave_class": "Banarasi" }
  ],
  "top_k": 5
}
```

### `POST /api/v1/verify` — Same-design verification

```bash
curl -X POST http://127.0.0.1:8000/api/v1/verify \
  -F "file1=@saree_a.jpg" -F "file2=@saree_b.jpg"
```

```json
{ "similarity": 0.9923, "is_same_design": true, "confidence": "high", "threshold": 0.9923 }
```

**Error handling:** invalid files return `400 Bad Request` with descriptive JSON.

---

## Frontend

The Streamlit frontend provides three interactive tabs:

| Tab | Functionality |
|---|---|
| 🔍 Gallery Retrieval Search | Upload a query saree → see top-K ranked gallery matches with thumbnails, scores, design metadata |
| ⚖️ Pairwise Verification | Upload two sarees → cosine similarity, same/different badge, confidence gauge |
| 📊 Benchmarks & Architecture | ConvNeXt-Tiny model specification, measured evaluation metrics |

---

## Test Suite

```bash
# All 44 tests (~70 seconds)
python3 -m pytest tests/ -v

# Unit tests only
python3 -m pytest tests/unit/ -v

# Integration tests (requires backend on port 8000)
python3 -m pytest tests/integration/ -v
```

**44 / 44 tests passing** across:

| Module | Tests |
|---|---|
| Config schema | 2 |
| Dataset loading | 3 |
| P×K sampler (P=8, K=4, cycle policy) | 6 |
| Dual-view model (shapes, L2-norm, gradient flow) | 6 |
| All loss functions | 11 |
| Training pipeline (LR schedule, reproducibility, grad clipping) | 5 |
| Evaluation & retrieval (FAISS, Recall@K, mAP) | 3 |
| Split integrity (zero leakage, disjoint identities) | 3 |
| MPS hardware | 1 |
| FastAPI integration | 4 |

---

## Limitations

1. **Dataset size**: 1,632 images across 542 identities is a small dataset. Recall@K plateaus at ~77% due to limited same-identity positives (most identities have only 3 images).
2. **Apple M2 GPU memory**: Dual-view processing of batch size 32 (64 concurrent streams) exceeds Apple M2's MPS memory budget. The trainer automatically falls back to batch size 16.
3. **MPS non-determinism**: MPS GPU operations are not guaranteed reproducible across runs.
4. **Dataset imbalance**: 303 identities have exactly 3 images; 239 have only 1.
5. **Near-duplicate ambiguity**: 77 near-duplicate image pairs exist across different labeled design identities.

---

## Hardware

| Environment | Supported | Notes |
|---|---|---|
| macOS Apple Silicon (M1/M2/M3/M4) | ✅ Primary | MPS acceleration, automatic batch fallback |
| Linux + NVIDIA GPU | ✅ | Set `device: "cuda"` in `config/default.yaml` |
| Linux / macOS CPU | ✅ | Set `device: "cpu"` — training will be slow |
| Windows | ⚠️ | Not tested |

---

## Checkpoint Hosting

To upload your trained checkpoint to Hugging Face Hub:

```bash
# 1. Install HF CLI
pip install huggingface_hub

# 2. Login
huggingface-cli login

# 3. Create model repo (one time)
huggingface-cli repo create ai-saree-pattern-identification --type model

# 4. Upload checkpoint and FAISS index
huggingface-cli upload Manojkb-666/ai-saree-pattern-identification \
  checkpoints/best_checkpoint.pt best_checkpoint.pt

huggingface-cli upload Manojkb-666/ai-saree-pattern-identification \
  checkpoints/faiss_gallery/faiss.index faiss.index
```

---

## Project Documents

| Document | Description |
|---|---|
| [RUN_PROJECT.md](RUN_PROJECT.md) | Complete startup guide with copy-paste commands |
| [PROJECT_STATUS.md](PROJECT_STATUS.md) | Architecture details, completed milestones, checkpoint inventory |
| [END_TO_END_TEST_REPORT.md](END_TO_END_TEST_REPORT.md) | Full test results and live API endpoint verification |
| [docs/architecture.md](docs/architecture.md) | Full mathematical specification with parameter budget |

---

## License

MIT License — Copyright (c) 2026 Manojkb-666 — see [LICENSE](LICENSE) for details.

---

*Built with PyTorch · ConvNeXt · FAISS · FastAPI · Streamlit*  
*GitHub: [Manojkb-666/ai-saree-pattern-identification](https://github.com/Manojkb-666/ai-saree-pattern-identification)*
