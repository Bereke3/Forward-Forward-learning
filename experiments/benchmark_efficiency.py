"""Benchmark saved best checkpoints without retraining.

Example:
    python -m experiments.benchmark_efficiency --experiment-name mnist_bestval_3seed
"""

import argparse
import csv
import json
import platform
import statistics
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.data.datasets import make_mnist_test_loader
from src.evaluation.efficiency import measure_inference, time_to_target
from src.models.backprop_mlp import BackpropMLP
from src.models.forward_forward_mlp import ForwardForwardMLP
from src.utils.device import choose_device


def mean_and_std(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else None,
    }


def load_model(path: Path, algorithm: str, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    widths = config["model"]["hidden_dims"]
    if algorithm == "backprop":
        model = BackpropMLP(hidden_dims=widths)
    elif algorithm == "forward-forward":
        model = ForwardForwardMLP(
            hidden_dims=widths,
            threshold=config["forward_forward"]["threshold"],
            learning_rate=config["training"]["learning_rate"],
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), config, checkpoint["epoch"]


def benchmark(
    experiment_name: str, results_dir: Path, device: torch.device,
    batch_size: int | None, warmup_batches: int, repeats: int, targets: list[float],
) -> dict:
    aggregate = json.loads(
        (results_dir / "metrics" / f"{experiment_name}_aggregate.json").read_text(encoding="utf-8")
    )
    records = {}
    effective_batch_size = batch_size
    test_loader = None
    for algorithm, group in aggregate["algorithms"].items():
        runs = []
        for seed in group["seeds"]:
            run_id = f"{algorithm}_{experiment_name}_seed{seed}"
            checkpoint_path = results_dir / "checkpoints" / f"{run_id}_best.pt"
            model, config, best_epoch = load_model(checkpoint_path, algorithm, device)
            if config["experiment"]["name"] != experiment_name or config["experiment"]["seed"] != seed:
                raise ValueError(f"Checkpoint identity does not match {run_id}")
            if test_loader is None:
                effective_batch_size = batch_size or config["dataset"]["batch_size"]
                test_loader = make_mnist_test_loader(config["dataset"], effective_batch_size)
            with (results_dir / "metrics" / f"{run_id}.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            timing = measure_inference(model, test_loader, device, warmup_batches, repeats)
            targets_for_run = {str(target): time_to_target(rows, target) for target in targets}
            runs.append({"seed": seed, "best_epoch": best_epoch, "inference": timing,
                         "time_to_target": targets_for_run})
            print(f"{run_id}: {timing['throughput_images_per_second']:.0f} images/s", flush=True)
        inference_fields = (
            "batch_latency_mean_ms", "batch_latency_p50_ms", "batch_latency_p95_ms",
            "amortized_ms_per_image", "throughput_images_per_second",
        )
        inference_summary = {
            field: mean_and_std([run["inference"][field] for run in runs])
            for field in inference_fields
        }
        target_summary = {}
        for target in targets:
            key = str(target)
            reached = [run["time_to_target"][key] for run in runs
                       if run["time_to_target"][key]["reached"]]
            target_summary[key] = {
                "reached_count": len(reached), "total_runs": len(runs),
                # Avoid reporting a biased mean if some seeds never reached the target.
                "training_seconds": (
                    mean_and_std([item["training_seconds"] for item in reached])
                    if len(reached) == len(runs) else None
                ),
                "epoch": (
                    mean_and_std([item["epoch"] for item in reached])
                    if len(reached) == len(runs) else None
                ),
            }
        records[algorithm] = {
            "runs": runs, "inference_summary": inference_summary,
            "time_to_target_summary": target_summary,
        }
    return {
        "experiment": experiment_name, "device": str(device),
        "platform": platform.platform(), "python_version": platform.python_version(),
        "torch_version": torch.__version__, "torch_cpu_threads": torch.get_num_threads(),
        "batch_size": effective_batch_size, "warmup_batches": warmup_batches,
        "repeats": repeats, "targets": targets,
        "method": "Full model.predict timed after host-to-device transfer; data loading excluded. "
                  "Each batch synchronized before and after timing. Time-to-target sums training "
                  "seconds through first qualifying validation epoch; validation time excluded.",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "algorithms": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark inference and time to target")
    parser.add_argument("--experiment-name", default="mnist_bestval_3seed")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--warmup-batches", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--targets", type=float, nargs="+", default=[0.90, 0.94, 0.95, 0.97])
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.warmup_batches < 0 or args.repeats <= 0:
        parser.error("warmup-batches must be nonnegative and repeats must be positive")
    if not args.targets or any(not 0 < target <= 1 for target in args.targets):
        parser.error("--targets must be values in (0, 1]")
    if len(args.targets) != len(set(args.targets)):
        parser.error("--targets must be unique")
    device = choose_device(args.device)
    result = benchmark(args.experiment_name, args.results_dir, device, args.batch_size,
                       args.warmup_batches, args.repeats, args.targets)
    output = args.results_dir / "metrics" / (
        f"{args.experiment_name}_efficiency_{device.type}_b{result['batch_size']}.json"
    )
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
