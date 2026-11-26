"""
Streamlit Web Application for Color-Invariant Saree Design Recognition.
Connects to the FastAPI backend (http://127.0.0.1:8000) with graceful
fallback to local in-process inference when the backend is offline.

Tabs:
    1. Gallery Retrieval Search
    2. Pairwise Verification
    3. Benchmarks & Architecture
"""

import os
import sys
import io
import json
from pathlib import Path

# Ensure project root is on sys.path regardless of Streamlit's working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from PIL import Image
import numpy as np
import streamlit as st
import requests
import torch

from config.schema import AppConfig
from models.registry import build_model
from data.preprocessing import get_eval_transform
from training.checkpoint import load_checkpoint
from retrieval.indexer import FAISSIndexer
from verification.verifier import SareeVerifier

st.set_page_config(
    page_title="Color-Invariant Saree Design Recognition",
    page_icon="🥻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Backend configuration ────────────────────────────────────────────────────
API_BASE_URL = os.environ.get("SAREE_API_URL", "http://127.0.0.1:8000")


def check_backend_health() -> tuple[bool, dict]:
    try:
        resp = requests.get(f"{API_BASE_URL}/api/v1/health", timeout=2.0)
        if resp.status_code == 200:
            return True, resp.json()
    except Exception:
        pass
    return False, {}


@st.cache_resource(show_spinner="Loading local inference engine (one-time)…")
def load_local_fallback():
    """Load full model + FAISS index locally. Called only when backend is offline."""
    import yaml
    root = _PROJECT_ROOT
    with open(root / "config" / "default.yaml") as f:
        cfg = AppConfig(**yaml.safe_load(f))

    device = torch.device(
        "mps" if (cfg.device == "mps" and torch.backends.mps.is_available()) else "cpu"
    )

    ckpt_p = root / "checkpoints" / "best_checkpoint.pt"
    if not ckpt_p.exists():
        fallback = root / "checkpoints" / "smoke_test" / "latest_checkpoint.pt"
        if fallback.exists():
            ckpt_p = fallback

    train_manifest = json.load(open(root / "data" / "manifests" / "train_manifest.json"))
    num_classes = len(set(r["class_name"] for r in train_manifest))
    model = build_model(cfg, num_classes=num_classes).to(device)

    if ckpt_p.exists():
        load_checkpoint(str(ckpt_p), model=model, device=device)
    model.eval()

    gallery_dir = root / "checkpoints" / "faiss_gallery"
    indexer = None
    if gallery_dir.exists():
        try:
            indexer = FAISSIndexer.load(str(gallery_dir))
        except Exception:
            pass

    eval_report = {}
    threshold = 0.9923
    eval_report_path = root / "data" / "evaluation_report.json"
    if eval_report_path.exists():
        try:
            eval_report = json.load(open(eval_report_path))
            threshold = eval_report.get("calibration", {}).get("eer_threshold", 0.9923)
        except Exception:
            pass

    verifier = SareeVerifier(default_threshold=threshold)
    transform = get_eval_transform(image_size=cfg.data.image_size)
    return model, indexer, verifier, device, transform, threshold, eval_report


# ── Load lightweight JSON report (no model weights) ─────────────────────────
_eval_report_path = _PROJECT_ROOT / "data" / "evaluation_report.json"
eval_report: dict = {}
local_thresh: float = 0.9923
if _eval_report_path.exists():
    try:
        eval_report = json.load(open(_eval_report_path))
        local_thresh = eval_report.get("calibration", {}).get("eer_threshold", 0.9923)
    except Exception:
        pass

# ── Backend health check ─────────────────────────────────────────────────────
backend_online, backend_meta = check_backend_health()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("System Status")
    if backend_online:
        st.success("🟢 FastAPI Backend: Online")
        st.caption(f"**Host:** `{API_BASE_URL}`")
        st.caption(f"**Device:** `{backend_meta.get('device', 'unknown')}`")
        st.caption(f"**Gallery:** `{backend_meta.get('gallery_indexed_images', 0)} images`")
        st.caption(f"**EER Threshold:** `{backend_meta.get('calibrated_threshold', local_thresh):.4f}`")
    else:
        st.warning("🟡 FastAPI Backend: Offline")
        st.caption("Using local in-process engine (slower).")
        st.code("uvicorn api.main:app --host 127.0.0.1 --port 8000")

    st.markdown("---")
    st.markdown("### Model Configuration")
    st.markdown("- **Backbone:** ConvNeXt-Tiny")
    st.markdown("- **Embedding Space:** 128-D Unit Hypersphere")
    st.markdown("- **View Processing:** RGB + BT.601 Grayscale")
    st.markdown("- **Similarity:** Cosine / Inner Product")

# ── Page header ──────────────────────────────────────────────────────────────
st.title("🥻 Color-Invariant Saree Design Recognition")
st.markdown(
    "**DeepLure AIE-CASE**: Metric Learning & Retrieval System for recognizing Indian saree "
    "weave patterns independently of dyeing palette or color variation."
)

tab1, tab2, tab3 = st.tabs([
    "🔍 Gallery Retrieval Search",
    "⚖️ Pairwise Verification",
    "📊 Benchmarks & Architecture"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — RETRIEVAL
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Retrieve Matching Saree Designs")
    st.write("Upload a saree image to search the reference gallery for identical weave patterns across any colorway.")

    col_q, col_res = st.columns([1, 2])

    with col_q:
        uploaded_query = st.file_uploader("Upload Query Saree", type=["jpg", "jpeg", "png"], key="retrieval_query")
        top_k = st.slider("Number of Matches (Top K)", min_value=1, max_value=10, value=5)

        query_img = None
        if uploaded_query:
            try:
                query_img = Image.open(uploaded_query).convert("RGB")
                st.image(query_img, caption=f"Query: {uploaded_query.name}", use_column_width=True)
            except Exception as e:
                st.error(f"Invalid image: {e}")
                query_img = None

    with col_res:
        if query_img is not None:
            matches = []

            # 1. Try FastAPI backend
            if backend_online:
                with st.spinner("Querying backend `/api/v1/retrieve`…"):
                    try:
                        uploaded_query.seek(0)
                        files = {"file": (uploaded_query.name, uploaded_query.getvalue(), "image/jpeg")}
                        resp = requests.post(
                            f"{API_BASE_URL}/api/v1/retrieve?top_k={top_k}",
                            files=files, timeout=15.0
                        )
                        if resp.status_code == 200:
                            matches = resp.json().get("matches", [])
                        else:
                            st.warning(f"Backend error {resp.status_code} — using local engine.")
                    except Exception as e:
                        st.warning(f"Backend unreachable ({e}) — using local engine.")

            # 2. Local fallback
            if not matches:
                with st.spinner("Loading local model and searching FAISS index…"):
                    try:
                        lm, li, lv, ld, lt, lth, _ = load_local_fallback()
                        if li is not None and li.total_vectors > 0:
                            tensor = lt(query_img).unsqueeze(0).to(ld)
                            with torch.no_grad():
                                q_emb = lm.embed(tensor, view="fused").cpu().numpy()
                            distances, _, meta = li.search(q_emb, top_k=top_k)
                            for rank, (sim, m) in enumerate(zip(distances[0], meta[0]), start=1):
                                matches.append({
                                    "rank": rank,
                                    "similarity": round(float(sim), 4),
                                    "design_id": m.get("design_id", "Unknown"),
                                    "class_name": m.get("class_name", "Unknown"),
                                    "image_path": m.get("path", "")
                                })
                        else:
                            st.warning("FAISS gallery not found. Run `python scripts/build_gallery.py`.")
                    except Exception as e:
                        st.error(f"Local engine error: {e}")

            # Display results
            if matches:
                st.success(f"Top {len(matches)} Matches from Reference Gallery")
                cols = st.columns(min(len(matches), 5))
                for idx, m in enumerate(matches):
                    with cols[idx % len(cols)]:
                        img_path = Path(m.get("image_path", ""))
                        if img_path.exists():
                            try:
                                st.image(Image.open(img_path).convert("RGB"), use_column_width=True)
                            except Exception:
                                st.text("[Thumbnail unavailable]")
                        else:
                            st.text("[File not found]")
                        st.markdown(f"**Rank {m.get('rank', idx+1)}**")
                        st.markdown(f"**Score:** `{m.get('similarity', 0.0):.4f}`")
                        st.caption(f"**Design:** {m.get('design_id', 'Unknown')}")
                        st.caption(f"**Weave:** {m.get('class_name', 'Unknown')}")
            else:
                st.info("No matches returned.")
        else:
            st.info("Upload an image on the left to begin retrieval.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — VERIFICATION
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Pairwise Saree Design Verification")
    st.write("Verify whether two sarees share the same weave design pattern, even if dyed in different colors.")

    col1, col2 = st.columns(2)
    img1, img2 = None, None
    file1, file2 = None, None

    with col1:
        file1 = st.file_uploader("Saree Image A", type=["jpg", "jpeg", "png"], key="verif_1")
        if file1:
            try:
                img1 = Image.open(file1).convert("RGB")
                st.image(img1, caption=f"Saree A: {file1.name}", use_column_width=True)
            except Exception as e:
                st.error(f"Invalid image A: {e}")
                img1 = None

    with col2:
        file2 = st.file_uploader("Saree Image B", type=["jpg", "jpeg", "png"], key="verif_2")
        if file2:
            try:
                img2 = Image.open(file2).convert("RGB")
                st.image(img2, caption=f"Saree B: {file2.name}", use_column_width=True)
            except Exception as e:
                st.error(f"Invalid image B: {e}")
                img2 = None

    current_threshold = float(backend_meta.get("calibrated_threshold", local_thresh))
    custom_thresh = st.slider(
        "Verification Decision Threshold",
        min_value=0.0, max_value=1.0,
        value=current_threshold, step=0.005,
        help="Calibrated on validation split at Equal Error Rate."
    )

    if img1 is not None and img2 is not None:
        verif_res = None

        # 1. Try backend
        if backend_online:
            with st.spinner("Querying backend `/api/v1/verify`…"):
                try:
                    file1.seek(0); file2.seek(0)
                    files = {
                        "file1": (file1.name, file1.getvalue(), "image/jpeg"),
                        "file2": (file2.name, file2.getvalue(), "image/jpeg")
                    }
                    resp = requests.post(
                        f"{API_BASE_URL}/api/v1/verify?threshold={custom_thresh}",
                        files=files, timeout=15.0
                    )
                    if resp.status_code == 200:
                        verif_res = resp.json()
                    else:
                        st.warning(f"Backend error {resp.status_code} — using local engine.")
                except Exception as e:
                    st.warning(f"Backend unreachable ({e}) — using local engine.")

        # 2. Local fallback
        if verif_res is None:
            with st.spinner("Computing embeddings locally…"):
                try:
                    lm, li, lv, ld, lt, lth, _ = load_local_fallback()
                    t1 = lt(img1).unsqueeze(0).to(ld)
                    t2 = lt(img2).unsqueeze(0).to(ld)
                    with torch.no_grad():
                        e1 = lm.embed(t1, view="fused").cpu().numpy()[0]
                        e2 = lm.embed(t2, view="fused").cpu().numpy()[0]
                    verif_res = lv.verify(e1, e2, threshold=custom_thresh)
                except Exception as e:
                    st.error(f"Local verification error: {e}")

        if verif_res:
            st.markdown("---")
            sim_val = verif_res.get("similarity", 0.0)
            is_same = verif_res.get("is_same_design", False)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Cosine Similarity", f"{sim_val:.4f}")
            with c2:
                st.metric("Decision Threshold", f"{custom_thresh:.4f}")
            with c3:
                if is_same:
                    st.success("✅ SAME DESIGN")
                else:
                    st.error("❌ DIFFERENT DESIGN")

            norm_sim = float(min(1.0, max(0.0, (sim_val + 1.0) / 2.0)))
            st.progress(norm_sim)
            st.caption(f"Normalized similarity: {norm_sim * 100:.1f}%")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — BENCHMARKS & ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Architecture Specification & Benchmark Results")

    col_arch, col_metrics = st.columns([1, 1])

    with col_arch:
        st.markdown("### Dual-View Siamese Backbone")
        st.markdown("""
        - **Backbone:** ConvNeXt-Tiny (Pretrained ImageNet-1K, 27.8M parameters)
        - **Dual-View:** RGB (224×224×3) + BT.601 Grayscale (224×224×3)
        - **Fusion:** L2Norm(z_rgb + z_gray) → 128-d unit sphere
        - **Embedding:** 128-dimensional unit hypersphere S¹²⁷
        - **Losses:**
          - Supervised Contrastive (w=1.0, τ=0.07)
          - Batch-Hard Triplet (w=0.5, α=0.3)
          - Cross-View Consistency (w=0.2)
          - Auxiliary Cross-Entropy (w=0.3, train only)
          - Colour Hard-Negative Mining (w=0.1, train only)
        """)

    with col_metrics:
        st.markdown("### Measured Evaluation Metrics (Test Split)")
        if eval_report:
            ret = eval_report.get("retrieval", {})
            ver = eval_report.get("verification", {})
            cal = eval_report.get("calibration", {})
            cc  = eval_report.get("cross_colour", {})

            st.write(f"**Recall@1:** `{ret.get('recall@1', 0.0) * 100:.2f}%`")
            st.write(f"**Recall@5:** `{ret.get('recall@5', 0.0) * 100:.2f}%`")
            st.write(f"**Recall@10:** `{ret.get('recall@10', 0.0) * 100:.2f}%`")
            st.write(f"**mAP:** `{ret.get('mAP', 0.0) * 100:.2f}%`")
            st.write(f"**Verification ROC-AUC:** `{ver.get('roc_auc', 0.0):.4f}`")
            st.write(f"**Equal Error Rate (EER):** `{ver.get('eer', 0.0) * 100:.2f}%`")
            st.write(f"**TAR @ FAR=0.01:** `{ver.get('tar@far_0.01', 0.0) * 100:.2f}%`")
            st.write(f"**Calibrated EER Threshold:** `{cal.get('eer_threshold', 0.9923):.4f}`")
            st.write(f"**Cross-Colour Separation:** `+{cc.get('separation_margin', 0.0):.4f}`")
        else:
            st.info("Run `python scripts/evaluate.py` to populate benchmark numbers.")
