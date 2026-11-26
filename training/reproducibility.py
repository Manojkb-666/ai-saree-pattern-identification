"""
Reproducibility utilities for Saree Design Recognition.
Seeds Python, NumPy, PyTorch, DataLoader workers, and audits manifest hashes.
Documents Apple Silicon MPS nondeterminism limitations.
"""

import os
import random
import hashlib
import platform
from pathlib import Path
from typing import Dict, Any
import numpy as np
import torch

def set_seed(seed: int = 42, deterministic: bool = True):
    """
    Sets seeds across Python, NumPy, PyTorch CPU, and PyTorch MPS/CUDA.
    Configures deterministic algorithms where supported.
    
    MPS Nondeterminism Note:
        On Apple Silicon MPS (Metal Performance Shaders), certain parallel atomic operations
        (such as atomic additions in depthwise convolutions or scatter/gather kernels)
        execute in non-deterministic floating-point order across GPU threadgroups.
        While seed setting ensures reproducible weights initialization, dataset shuffling,
        and augmentations, bit-exact floating-point reproducibility on MPS across distinct runs
        is constrained by Apple's Metal hardware driver implementation.
        warn_only=True ensures operations that lack deterministic MPS kernels will emit warnings
        rather than crashing execution.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass

def seed_worker(worker_id: int):
    """
    Seed worker function for PyTorch DataLoader.
    Ensures each DataLoader worker process receives an independent, reproducible seed.
    """
    worker_seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def compute_file_hash(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def get_environment_manifest() -> Dict[str, Any]:
    """
    Collects execution environment specifications and dataset manifest SHA-256 hashes
    to document data and system provenance for every experiment run.
    """
    manifest_dir = Path("data/manifests")
    manifest_hashes = {}
    if manifest_dir.exists():
        for mf in sorted(manifest_dir.glob("*.json")):
            manifest_hashes[mf.name] = compute_file_hash(mf)

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
        "mps_built": torch.backends.mps.is_built(),
        "manifest_hashes": manifest_hashes
    }
