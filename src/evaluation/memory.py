"""Process RSS plus CUDA allocator peak, recorded separately."""

import os
import resource
import sys

import psutil
import torch


def reset_cuda_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def memory_snapshot(device: torch.device) -> dict[str, float | None]:
    rss = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    cuda_peak = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        if device.type == "cuda" else None
    )
    return {"process_rss_mb": rss, "cuda_peak_allocated_mb": cuda_peak}


def process_peak_rss_mb() -> float:
    """OS high-water RSS for this process, in MiB (Darwin bytes; Linux KiB)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return raw / divisor

