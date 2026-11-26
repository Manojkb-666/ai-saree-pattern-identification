"""
Memory Monitoring and Dynamic Batch-Size Fallback Utility.
Monitors unified memory on Apple Silicon MPS and process RSS memory.
Uses standard library 'resource' with optional 'psutil' integration.
"""

import os
import gc
import resource
import torch

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

class MemoryTracker:
    def __init__(self, device: torch.device):
        self.device = device
        self.is_mps = (device.type == "mps")

    def get_memory_info(self) -> dict:
        # ru_maxrss is in bytes on macOS Darwin
        max_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        max_rss_gb = round(max_rss_bytes / (1024 ** 3), 3)

        info = {
            "device": str(self.device),
            "ram_used_gb": max_rss_gb
        }

        if HAS_PSUTIL:
            try:
                proc = psutil.Process(os.getpid())
                info["ram_used_gb"] = round(proc.memory_info().rss / (1024 ** 3), 3)
                info["ram_total_gb"] = round(psutil.virtual_memory().total / (1024 ** 3), 2)
                info["ram_percent"] = psutil.virtual_memory().percent
            except Exception:
                pass

        if self.is_mps and hasattr(torch.mps, "current_allocated_memory"):
            try:
                info["mps_allocated_mb"] = round(torch.mps.current_allocated_memory() / (1024 ** 2), 2)
                info["mps_driver_allocated_mb"] = round(torch.mps.driver_allocated_memory() / (1024 ** 2), 2)
            except Exception:
                info["mps_allocated_mb"] = "unavailable"
        return info

    def clean_memory(self):
        gc.collect()
        if self.is_mps and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

def batch_fallback(current_p: int, current_k: int) -> tuple[int, int]:
    """
    Computes a reduced (P, K) configuration upon encountering an OOM condition.
    Halves P first to preserve K for metric learning pair formation.
    """
    if current_p > 4:
        new_p = current_p // 2
        new_k = current_k
    elif current_k > 2:
        new_p = current_p
        new_k = current_k // 2
    else:
        new_p = max(2, current_p // 2)
        new_k = max(2, current_k)
    return new_p, new_k
