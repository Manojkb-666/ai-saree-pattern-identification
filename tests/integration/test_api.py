"""
Integration test suite for FastAPI Saree Design Recognition Service.
Tests end-to-end inference:
    - /api/v1/health: health check and gallery status
    - /api/v1/embed: 128-d normalized embedding generation
    - /api/v1/retrieve: FAISS gallery top-K retrieval
    - /api/v1/verify: pairwise design verification
"""

import pytest
import io
import json
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient

from api.main import app, load_service

@pytest.fixture(scope="module")
def client():
    load_service()
    with TestClient(app) as test_client:
        yield test_client

def test_api_health(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["gallery_indexed_images"] > 0
    assert "calibrated_threshold" in data

def test_api_embed_endpoint(client):
    # Create test image in memory
    img = Image.new("RGB", (224, 224), color=(200, 100, 50))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    response = client.post(
        "/api/v1/embed",
        files={"file": ("test_saree.jpg", buf, "image/jpeg")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["embedding_dim"] == 128
    assert abs(data["l2_norm"] - 1.0) < 1e-4
    assert len(data["embedding"]) == 128

def test_api_retrieve_endpoint(client):
    # Use real image from dataset
    manifest = json.load(open("data/manifests/test_manifest.json"))
    sample_path = Path(manifest[0]["image_path"])

    with open(sample_path, "rb") as f:
        img_bytes = f.read()

    response = client.post(
        "/api/v1/retrieve?top_k=5",
        files={"file": (sample_path.name, img_bytes, "image/jpeg")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["top_k"] == 5
    assert len(data["matches"]) == 5
    assert data["matches"][0]["rank"] == 1
    assert "similarity" in data["matches"][0]
    assert "design_id" in data["matches"][0]

def test_api_verify_endpoint(client):
    manifest = json.load(open("data/manifests/test_manifest.json"))
    # Load 2 images of same design or different designs
    img_a = Path(manifest[0]["image_path"])
    img_b = Path(manifest[1]["image_path"])

    with open(img_a, "rb") as f:
        bytes_a = f.read()
    with open(img_b, "rb") as f:
        bytes_b = f.read()

    response = client.post(
        "/api/v1/verify",
        files={
            "file1": (img_a.name, bytes_a, "image/jpeg"),
            "file2": (img_b.name, bytes_b, "image/jpeg")
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "is_same_design" in data
    assert "similarity" in data
    assert "threshold" in data
    assert "confidence" in data
