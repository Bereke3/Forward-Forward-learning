"""Inference timing and validation time-to-target calculations."""

import statistics
from itertools import islice

import numpy as np
import torch

from src.evaluation.timing import elapsed_since, start_timer


def time_to_target(rows: list[dict], target: float) -> dict:
    """Use cumulative training-only seconds through the first qualifying epoch."""
    if not 0 < target <= 1:
        raise ValueError("target must be in (0, 1]")
    elapsed = 0.0
    previous_epoch = 0
    for row in rows:
        epoch = int(row["epoch"])
        if epoch <= previous_epoch:
            raise ValueError("epochs must be strictly increasing")
        previous_epoch = epoch
        elapsed += float(row["training_seconds"])
        if float(row["validation_accuracy"]) >= target:
            return {"reached": True, "epoch": epoch, "training_seconds": elapsed}
    return {"reached": False, "epoch": None, "training_seconds": None}


@torch.inference_mode()
def measure_inference(
    model, loader, device: torch.device, warmup_batches: int = 5, repeats: int = 3,
) -> dict:
    """Time complete batched predict calls, excluding data loading and host-to-device transfer."""
    if warmup_batches < 0 or repeats < 1:
        raise ValueError("warmup_batches must be nonnegative and repeats must be positive")
    model.eval()
    for images, _ in islice(loader, warmup_batches):
        model.predict(images.to(device))
    latencies = []
    samples = 0
    for _ in range(repeats):
        for images, _ in loader:
            images = images.to(device)
            start = start_timer(device)
            model.predict(images)
            latencies.append(elapsed_since(start, device))
            samples += images.shape[0]
    if not samples:
        raise ValueError("Inference loader contained no examples")
    total = sum(latencies)
    return {
        "batch_latency_mean_ms": 1000 * statistics.mean(latencies),
        "batch_latency_p50_ms": 1000 * float(np.percentile(latencies, 50)),
        "batch_latency_p95_ms": 1000 * float(np.percentile(latencies, 95)),
        "amortized_ms_per_image": 1000 * total / samples,
        "throughput_images_per_second": samples / total,
        "timed_batches": len(latencies), "timed_images": samples,
    }
