"""
FastAPI Inference Service for Saree Design Recognition.
Endpoints:
    - GET /api/v1/health: Service health, model info, and gallery status.
    - POST /api/v1/embed: Generates 128-dimensional L2-normalized embedding for an uploaded saree image.
    - POST /api/v1/retrieve: Searches reference FAISS gallery for matching designs.
    - POST /api/v1/verify: Verifies whether two uploaded sarees represent the same design identity.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
from contextlib import asynccontextmanager
import io
import json
import yaml
from PIL import Image
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config.schema import AppConfig
from models.registry import build_model
from data.preprocessing import get_eval_transform
from training.checkpoint import load_checkpoint
from retrieval.indexer import FAISSIndexer
from verification.verifier import SareeVerifier

# Global service state
STATE: Dict[str, Any] = {
    "model": None,
    "indexer": None,
    "verifier": None,
    "device": None,
    "transform": None,
    "config": None,
    "checkpoint_path": None,
    "calibrated_threshold": 0.72
}

def load_service(
    config_path: str = "config/default.yaml",
    checkpoint_path: str = "checkpoints/best_checkpoint.pt",
    gallery_dir: str = "checkpoints/faiss_gallery"
):
    with open(config_path, "r") as f:
        cfg_dict = yaml.safe_load(f)
    config = AppConfig(**cfg_dict)

    device = torch.device(
        "mps" if (config.device == "mps" and torch.backends.mps.is_available()) else "cpu"
    )

    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        fallback = Path("checkpoints/smoke_test/latest_checkpoint.pt")
        if fallback.exists():
            ckpt_file = fallback

    # Number of classes from manifest
    train_manifest = json.load(open("data/manifests/train_manifest.json"))
    num_classes = len(set(r["class_name"] for r in train_manifest))

    model = build_model(config, num_classes=num_classes).to(device)
    if ckpt_file.exists():
        load_checkpoint(str(ckpt_file), model=model, device=device)
    model.eval()

    # Load FAISS gallery if exists
    indexer = None
    if Path(gallery_dir).exists():
        try:
            indexer = FAISSIndexer.load(gallery_dir)
        except Exception as e:
            print(f"Warning: Could not load FAISS index: {e}")

    # Load calibration threshold
    eval_report_p = Path("data/evaluation_report.json")
    threshold = 0.72
    if eval_report_p.exists():
        try:
            rep = json.load(open(eval_report_p))
            threshold = rep.get("calibration", {}).get("eer_threshold", 0.72)
        except Exception:
            pass

    STATE["model"] = model
    STATE["indexer"] = indexer
    STATE["verifier"] = SareeVerifier(default_threshold=threshold)
    STATE["device"] = device
    STATE["transform"] = get_eval_transform(image_size=config.data.image_size)
    STATE["config"] = config
    STATE["checkpoint_path"] = str(ckpt_file)
    STATE["calibrated_threshold"] = threshold

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_service()
    yield

app = FastAPI(
    title="Color-Invariant Saree Design Recognition API",
    description="DeepLure AIE-CASE: Metric Learning Retrieval & Verification Service",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def process_upload_image(file_bytes: bytes) -> torch.Tensor:
    try:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {e}")

    transform = STATE["transform"]
    tensor = transform(img).unsqueeze(0).to(STATE["device"])
    return tensor

@app.get("/api/v1/health")
def health():
    return {
        "status": "healthy",
        "device": str(STATE["device"]),
        "checkpoint": STATE["checkpoint_path"],
        "gallery_indexed_images": STATE["indexer"].total_vectors if STATE["indexer"] else 0,
        "calibrated_threshold": STATE["calibrated_threshold"]
    }

@app.post("/api/v1/embed")
async def embed_image(file: UploadFile = File(...)):
    """Generates 128-dimensional L2-normalized embedding."""
    file_bytes = await file.read()
    tensor = process_upload_image(file_bytes)

    with torch.no_grad():
        emb = STATE["model"].embed(tensor, view="fused")
    emb_np = emb.cpu().numpy()[0]

    return {
        "filename": file.filename,
        "embedding_dim": len(emb_np),
        "l2_norm": float(np.linalg.norm(emb_np)),
        "embedding": [round(float(x), 5) for x in emb_np]
    }

@app.post("/api/v1/retrieve")
async def retrieve_matches(
    file: UploadFile = File(...),
    top_k: int = Query(default=5, ge=1, le=50)
):
    """Searches reference gallery for top matching saree designs."""
    if STATE["indexer"] is None or STATE["indexer"].total_vectors == 0:
        raise HTTPException(status_code=503, detail="FAISS gallery index is not built or empty.")

    file_bytes = await file.read()
    tensor = process_upload_image(file_bytes)

    with torch.no_grad():
        emb = STATE["model"].embed(tensor, view="fused")
    emb_np = emb.cpu().numpy()

    distances, indices, results_meta = STATE["indexer"].search(emb_np, top_k=top_k)

    matches = []
    for rank, (sim, meta) in enumerate(zip(distances[0], results_meta[0]), start=1):
        matches.append({
            "rank": rank,
            "similarity": round(float(sim), 4),
            "design_id": meta.get("design_id", "Unknown"),
            "class_name": meta.get("class_name", "Unknown"),
            "image_path": meta.get("path", "")
        })

    return {
        "query_file": file.filename,
        "top_k": top_k,
        "matches": matches
    }

@app.post("/api/v1/verify")
async def verify_pair(
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
    threshold: Optional[float] = Query(default=None)
):
    """Verifies whether two uploaded saree images belong to the same design identity."""
    bytes1 = await file1.read()
    bytes2 = await file2.read()

    t1 = process_upload_image(bytes1)
    t2 = process_upload_image(bytes2)

    with torch.no_grad():
        e1 = STATE["model"].embed(t1, view="fused").cpu().numpy()[0]
        e2 = STATE["model"].embed(t2, view="fused").cpu().numpy()[0]

    res = STATE["verifier"].verify(e1, e2, threshold=threshold)

    return {
        "file1": file1.filename,
        "file2": file2.filename,
        "is_same_design": res["is_same_design"],
        "similarity": res["similarity"],
        "threshold": res["threshold"],
        "confidence": res["confidence"]
    }
