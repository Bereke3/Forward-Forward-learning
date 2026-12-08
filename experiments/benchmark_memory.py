"""Compare training memory using a fresh subprocess for every algorithm and seed.

Example:
    python -m experiments.benchmark_memory --device cpu
"""

import argparse
import json
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.utils.config import load_config
from src.utils.device import choose_device


def mean_and_std(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else None,
    }


def summarize_memory(runs: list[dict]) -> dict:
    grouped = {}
    for run in runs:
        grouped.setdefault(run["algorithm"], []).append(run)
    result = {}
    for algorithm, group in grouped.items():
        metrics = {
            "peak_process_rss_mb": [run["peak_process_rss_mb"] for run in group],
            "pre_training_rss_mb": [run["before_training"]["rss_mb"] for run in group],
            "peak_growth_during_training_mb": [
                run["peak_growth_during_training_mb"] for run in group
            ],
        }
        if "cuda_peak_allocated_mb" in group[0]:
            metrics["cuda_peak_allocated_mb"] = [
                run["cuda_peak_allocated_mb"] for run in group
            ]
            metrics["cuda_peak_reserved_mb"] = [
                run["cuda_peak_reserved_mb"] for run in group
            ]
        result[algorithm] = {
            "seeds": [run["seed"] for run in group],
            "metrics": {key: mean_and_std(values) for key, values in metrics.items()},
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated training peak memory benchmark")
    parser.add_argument("--config", default="configs/mnist.yaml")
    parser.add_argument("--algorithm", choices=("backprop", "forward-forward", "both"), default="both")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-batches", type=int, default=None,
                        help="Only for a quick smoke test")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--depths", type=int, nargs="+", default=None,
                        help="Compare uniform-width networks at these depths")
    parser.add_argument("--width", type=int, default=None)
    args = parser.parse_args()
    if args.epochs < 1 or (args.max_batches is not None and args.max_batches < 1):
        parser.error("--epochs and --max-batches must be positive")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("--seeds must be unique")
    config = load_config(args.config)
    if args.depths is not None and (any(depth < 1 for depth in args.depths)
                                   or len(args.depths) != len(set(args.depths))):
        parser.error("--depths must be unique positive integers")
    if args.width is not None and args.width < 1:
        parser.error("--width must be positive")
    if args.width is not None and args.depths is None:
        parser.error("--width requires --depths")
    depths = args.depths if args.depths is not None else [len(config["model"]["hidden_dims"])]
    width = args.width or config["model"]["hidden_dims"][0]
    device = choose_device(args.device)
    algorithms = ("backprop", "forward-forward") if args.algorithm == "both" else (args.algorithm,)
    runs = []
    for depth in depths:
        for seed in args.seeds:
            for algorithm in algorithms:
                command = [
                    sys.executable, "-m", "experiments.memory_worker",
                    "--config", args.config, "--algorithm", algorithm,
                    "--seed", str(seed), "--epochs", str(args.epochs),
                    "--device", str(device),
                ]
                if args.depths is not None:
                    command.extend(("--depth", str(depth), "--width", str(width)))
                if args.max_batches is not None:
                    command.extend(("--max-batches", str(args.max_batches)))
                completed = subprocess.run(command, capture_output=True, text=True, check=False)
                if completed.returncode:
                    raise RuntimeError(
                        f"Memory worker failed for depth {depth}, {algorithm}, seed {seed}:\n"
                        f"{completed.stderr}"
                    )
                run = json.loads(completed.stdout.strip().splitlines()[-1])
                runs.append(run)
                print(f"depth {depth} {algorithm} seed {seed}: "
                      f"peak RSS {run['peak_process_rss_mb']:.1f} MiB", flush=True)
    summary_by_depth = {
        str(depth): summarize_memory([run for run in runs if run["depth"] == depth])
        for depth in depths
    }
    report = {
        "device": str(device), "platform": platform.platform(),
        "epochs": args.epochs, "max_batches": args.max_batches,
        "depths": depths, "width": width if args.depths is not None else None,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "One fresh process per algorithm and seed. Peak process RSS is the OS "
                  "ru_maxrss high-water mark over imports, MNIST loading, model creation and "
                  "training. Pre-training RSS is measured after loading data and model. "
                  "Peak growth is the increase in the process high-water mark during training. "
                  "No validation, test, or checkpoint writing occurs in these workers. "
                  "MPS driver allocation is only sampled before and after training, not peaked.",
        "runs": runs, "summary_by_depth": summary_by_depth,
    }
    output_dir = args.results_dir / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_smoke{args.max_batches}" if args.max_batches is not None else ""
    depth_label = f"_depth_w{width}" if args.depths is not None else ""
    output = output_dir / (
        f"mnist_memory{depth_label}_{device.type}_e{args.epochs}_{len(args.seeds)}seed{suffix}.json"
    )
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
