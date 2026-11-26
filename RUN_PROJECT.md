# RUN_PROJECT.md — DeepLure AIE-CASE: Color-Invariant Saree Design Recognition

> Complete startup guide for macOS Apple Silicon (M1/M2/M3/M4).

---

## Prerequisites

| Requirement | Verified Version |
|---|---|
| macOS | 26.6.2 arm64 |
| Python | 3.14.6 (`/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`) |
| PyTorch | 2.15.0 (MPS-enabled) |
| FAISS-CPU | 1.16.0 |
| Streamlit | ≥ 1.30 |
| FastAPI + Uvicorn | ≥ 0.110 |

Install all dependencies from the project root:

```bash
cd "/path/to/ai-saree-pattern-identification"
pip install -r requirements.txt
```

---

## Quick Start (Two Terminals)

### Terminal 1 — FastAPI Backend

```bash
cd "/path/to/ai-saree-pattern-identification"
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Expected startup output:
```
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

The backend loads:
- `checkpoints/best_checkpoint.pt` — trained ConvNeXt-Tiny dual-view model (339.6 MB)
- `checkpoints/faiss_gallery/faiss.index` — FAISS L2 index (1,632 embeddings)
- `checkpoints/faiss_gallery/metadata.json` — gallery metadata

### Terminal 2 — Streamlit Frontend

```bash
cd "/path/to/ai-saree-pattern-identification"
streamlit run frontend/app.py --server.port 8501 --server.headless true
```

Then open **http://localhost:8501** in your browser.

---

## Service URLs

| Service | URL | Status Endpoint |
|---|---|---|
| FastAPI Backend | http://127.0.0.1:8000 | `GET /api/v1/health` |
| API Docs (Swagger) | http://127.0.0.1:8000/docs | Interactive |
| API Docs (ReDoc) | http://127.0.0.1:8000/redoc | Reference |
| Streamlit Frontend | http://localhost:8501 | (page load) |

---

## API Endpoint Reference

### `GET /api/v1/health`

```bash
curl -s http://127.0.0.1:8000/api/v1/health | python3 -m json.tool
```

Example response:
```json
{
  "status": "healthy",
  "device": "mps",
  "gallery_indexed_images": 1632,
  "calibrated_threshold": 0.9923,
  "model": "convnext_tiny_dual_view"
}
```

---

### `POST /api/v1/embed` — Get 128-d embedding for an image

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/embed \
  -F "file=@/path/to/saree.jpg" | python3 -m json.tool
```

Example response:
```json
{
  "embedding": [0.0821, -0.0432, ...],  // 128 floats, L2-norm = 1.0
  "embedding_dim": 128,
  "l2_norm": 1.0
}
```

---

### `POST /api/v1/retrieve` — Find similar designs from gallery

```bash
curl -s -X POST "http://127.0.0.1:8000/api/v1/retrieve?top_k=5" \
  -F "file=@/path/to/saree.jpg" | python3 -m json.tool
```

Example response:
```json
{
  "results": [
    {
      "rank": 1,
      "similarity": 0.9947,
      "design_id": "Banarasi/image16",
      "weave_class": "Banarasi",
      "filename": "image16_jpeg.rf.xxx.jpg"
    },
    ...
  ],
  "top_k": 5
}
```

---

### `POST /api/v1/verify` — Verify if two images are the same design

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/verify \
  -F "file_a=@/path/to/saree_a.jpg" \
  -F "file_b=@/path/to/saree_b.jpg" | python3 -m json.tool
```

Example response:
```json
{
  "similarity": 0.9923,
  "is_same_design": true,
  "confidence": "high",
  "threshold": 0.9923
}
```

---

### Error Handling

Invalid file input returns `400 Bad Request`:
```json
{
  "detail": "Invalid image file: cannot identify image file"
}
```

---

## Run the Full Test Suite

```bash
cd "/path/to/ai-saree-pattern-identification"
python3 -m pytest tests/ -v
```

Expected: **44 passed** across 10 test modules in ~34 seconds.

Run only fast unit tests:
```bash
python3 -m pytest tests/unit/ -v
```

Run integration tests (requires backend running on port 8000):
```bash
python3 -m pytest tests/integration/ -v
```

---

## Run Evaluation

Evaluate the trained model against the test split:

```bash
cd "/path/to/ai-saree-pattern-identification"
python3 scripts/evaluate.py
```

Results are saved to `data/evaluation_report.json`.

---

## Rebuild the FAISS Gallery

If you need to rebuild the reference gallery index:

```bash
cd "/path/to/ai-saree-pattern-identification"
python3 scripts/build_gallery.py
```

Output: `checkpoints/faiss_gallery/faiss.index` and `checkpoints/faiss_gallery/metadata.json`.

---

## Run the Smoke Test (2-epoch training verification)

```bash
cd "/path/to/ai-saree-pattern-identification"
python3 scripts/smoke_test.py
```

> ⚠️ This trains for 2 epochs on 10% of the dataset. It does **not** overwrite the production checkpoint.

---

## Apple Silicon MPS Notes

- **Device priority**: MPS → CPU (automatic fallback)
- **Batch size**: Production uses P=8, K=4 (batch=32). On Apple M2 with limited VRAM, the model falls back to P=4, K=4 (batch=16) automatically.
- **MPS non-determinism**: MPS operations are not guaranteed deterministic across runs; CPU seeds are set for reproducibility of non-MPS operations.
- **Memory monitoring**: The training loop monitors GPU memory and applies fallback automatically.

---

## Project Structure

```
AI Saree patterns identify/
├── api/                    # FastAPI backend
│   └── main.py
├── checkpoints/            # Trained model weights & FAISS gallery
│   ├── best_checkpoint.pt       (339.6 MB)
│   ├── latest_checkpoint.pt     (339.6 MB)
│   ├── checkpoint_epoch_5.pt
│   ├── faiss_gallery/
│   │   ├── faiss.index          (1,632 embeddings)
│   │   └── metadata.json
│   └── smoke_test/
├── config/                 # YAML configuration
├── data/                   # Dataset splits, manifests, reports
├── docs/                   # Architecture documentation
├── evaluation/             # Evaluation pipeline
├── frontend/               # Streamlit UI
│   └── app.py
├── losses/                 # All loss function implementations
├── models/                 # ConvNeXt dual-view model
├── retrieval/              # FAISS indexer
├── scripts/                # Training, evaluation, gallery scripts
├── tests/                  # Unit and integration tests
│   ├── unit/
│   └── integration/
├── training/               # Trainer, scheduler, checkpoint manager
├── verification/           # Verification/calibration module
├── requirements.txt
├── pyproject.toml
└── Makefile
```

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `Connection refused` on port 8000 | Start the backend: `uvicorn api.main:app --host 127.0.0.1 --port 8000` |
| `Connection refused` on port 8501 | Start the frontend: `streamlit run frontend/app.py` |
| `kIOGPUCommandBufferCallbackErrorOutOfMemory` | Reduce batch size; the model automatically falls back to P=4,K=4 |
| `faiss` import error | Run `pip install faiss-cpu` |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` from project root |
| Checkpoint not found | Verify `checkpoints/best_checkpoint.pt` exists (339.6 MB) |
| Slow inference | Model runs on MPS by default; ensure no other GPU-intensive processes are running |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DEVICE` | `mps` (auto-detected) | Force `cpu` or `mps` |
| `CHECKPOINT_PATH` | `checkpoints/best_checkpoint.pt` | Override checkpoint |
| `GALLERY_PATH` | `checkpoints/faiss_gallery` | Override gallery directory |
| `PORT` | `8000` | Backend port |

---

*Generated: 2026-11-21 | Project: DeepLure AIE-CASE v1.0*
