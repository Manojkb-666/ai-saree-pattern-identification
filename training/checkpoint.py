"""
Checkpoint Manager for Saree Design Recognition.
Saves and restores model weights, optimizer, scheduler, RNG states, and experiment metadata.
"""

import os
import random
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from training.reproducibility import get_environment_manifest

def save_checkpoint(
    path: str,
    epoch: int,
    global_step: int,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Optional[_LRScheduler],
    val_loss: float,
    best_val_loss: float,
    config: Optional[Dict[str, Any]] = None,
    extra_meta: Optional[Dict[str, Any]] = None
) -> Path:
    out_path = Path(path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng_states = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state()
    }

    env_manifest = get_environment_manifest()

    checkpoint_data = {
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "val_loss": val_loss,
        "best_val_loss": best_val_loss,
        "config": config,
        "rng_states": rng_states,
        "manifest_hashes": env_manifest["manifest_hashes"],
        "extra_meta": extra_meta or {}
    }

    torch.save(checkpoint_data, out_path)
    return out_path

def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[_LRScheduler] = None,
    device: Optional[torch.device] = None,
    restore_rng: bool = True
) -> Dict[str, Any]:
    in_path = Path(path).resolve()
    if not in_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {in_path}")

    map_location = device if device is not None else "cpu"
    checkpoint_data = torch.load(in_path, map_location=map_location, weights_only=False)

    # 1. Restore model state
    model.load_state_dict(checkpoint_data["model_state_dict"])

    # 2. Restore optimizer state
    if optimizer is not None and checkpoint_data.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint_data["optimizer_state_dict"])

    # 3. Restore scheduler state
    if scheduler is not None and checkpoint_data.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint_data["scheduler_state_dict"])

    # 4. Restore RNG states if requested
    if restore_rng and "rng_states" in checkpoint_data:
        rng = checkpoint_data["rng_states"]
        if "python" in rng:
            random.setstate(rng["python"])
        if "numpy" in rng:
            np.random.set_state(rng["numpy"])
        if "torch" in rng:
            torch_state = rng["torch"]
            if isinstance(torch_state, torch.Tensor):
                torch_state = torch_state.cpu()
            torch.set_rng_state(torch_state)

    return checkpoint_data
