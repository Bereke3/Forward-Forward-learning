"""Run one algorithm and seed in a fresh process for a memory measurement."""

import argparse
import json
import os
import platform

import psutil
import torch

from src.data.datasets import make_mnist_loaders
from src.evaluation.memory import process_peak_rss_mb
from src.evaluation.timing import synchronize
from src.models.backprop_mlp import BackpropMLP
from src.models.forward_forward_mlp import ForwardForwardMLP
from src.training.bp_trainer import train_bp_epoch
from src.training.ff_trainer import train_ff_epoch
from src.utils.config import load_config
from src.utils.device import choose_device
from src.utils.seed import set_seed


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def device_memory_snapshot(device: torch.device) -> dict:
    if device.type == "cuda":
        return {
            "cuda_allocated_mb": torch.cuda.memory_allocated(device) / (1024 * 1024),
            "cuda_reserved_mb": torch.cuda.memory_reserved(device) / (1024 * 1024),
        }
    if device.type == "mps":
        return {
            "mps_current_allocated_mb": torch.mps.current_allocated_memory() / (1024 * 1024),
            "mps_driver_allocated_mb": torch.mps.driver_allocated_memory() / (1024 * 1024),
        }
    return {}


def run_worker(config: dict, algorithm: str, seed: int, epochs: int,
               device: torch.device, max_batches: int | None = None,
               depth: int | None = None, width: int | None = None) -> dict:
    set_seed(seed)
    train_loader, _, _ = make_mnist_loaders(config["dataset"], seed)
    widths = config["model"]["hidden_dims"]
    if depth is not None:
        widths = [width or widths[0]] * depth
    lr = config["training"]["learning_rate"]
    if algorithm == "backprop":
        model = BackpropMLP(hidden_dims=widths).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif algorithm == "forward-forward":
        model = ForwardForwardMLP(
            hidden_dims=widths, threshold=config["forward_forward"]["threshold"],
            learning_rate=lr,
        ).to(device)
        generator = torch.Generator().manual_seed(seed + 2)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    synchronize(device)
    before = {
        "rss_mb": rss_mb(), "process_peak_rss_mb": process_peak_rss_mb(),
        **device_memory_snapshot(device),
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    training = []
    for _ in range(epochs):
        if algorithm == "backprop":
            training.append(train_bp_epoch(model, train_loader, optimizer, device, max_batches))
        else:
            training.append(train_ff_epoch(model, train_loader, device, generator, max_batches))
    synchronize(device)
    after = {
        "rss_mb": rss_mb(), "process_peak_rss_mb": process_peak_rss_mb(),
        **device_memory_snapshot(device),
    }
    result = {
        "algorithm": algorithm, "seed": seed, "device": str(device),
        "depth": len(widths), "hidden_dims": widths,
        "epochs": epochs, "max_batches": max_batches,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "before_training": before, "after_training": after,
        "peak_process_rss_mb": after["process_peak_rss_mb"],
        "peak_growth_during_training_mb": max(
            0.0, after["process_peak_rss_mb"] - before["process_peak_rss_mb"]
        ),
        "total_training_seconds": sum(row["training_seconds"] for row in training),
        "python_version": platform.python_version(), "torch_version": torch.__version__,
    }
    if device.type == "cuda":
        result["cuda_peak_allocated_mb"] = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        result["cuda_peak_reserved_mb"] = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="One isolated memory benchmark worker")
    parser.add_argument("--config", default="configs/mnist.yaml")
    parser.add_argument("--algorithm", choices=("backprop", "forward-forward"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    args = parser.parse_args()
    if args.epochs < 1 or (args.max_batches is not None and args.max_batches < 1):
        parser.error("--epochs and --max-batches must be positive")
    if (args.depth is not None and args.depth < 1) or (args.width is not None and args.width < 1):
        parser.error("--depth and --width must be positive")
    config = load_config(args.config)
    result = run_worker(config, args.algorithm, args.seed, args.epochs,
                        choose_device(args.device), args.max_batches, args.depth, args.width)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
