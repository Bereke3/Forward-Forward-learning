"""Run a reproducible MNIST baseline. Example: python run.py --algorithm both."""

import argparse
import copy
import csv
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.data.datasets import make_loaders
from src.evaluation.memory import memory_snapshot, reset_cuda_peak
from src.evaluation.metrics import evaluate
from src.models.backprop_mlp import BackpropMLP
from src.models.forward_forward_mlp import ForwardForwardMLP
from src.training.bp_trainer import train_bp_epoch
from src.training.ff_trainer import train_ff_epoch
from src.utils.config import load_config
from src.utils.device import choose_device
from src.utils.seed import set_seed


def save_checkpoint(path: Path, model, config: dict, epoch: int, algorithm: str,
                    optimizer=None) -> None:
    checkpoint = {"model_state": model.state_dict(), "config": config, "epoch": epoch}
    if algorithm == "backprop":
        checkpoint["optimizer_state"] = optimizer.state_dict()
    else:
        checkpoint["optimizer_states"] = [layer.optimizer.state_dict() for layer in model.layers]
    torch.save(checkpoint, path)


def summarize_runs(summaries: list[dict], output_dir: Path, experiment_name: str) -> Path:
    """Aggregate independent seeds without mixing algorithms or smoke runs."""
    grouped = {}
    for summary in summaries:
        grouped.setdefault(summary["algorithm"], []).append(summary)
    aggregate = {"experiment": experiment_name, "runs": len(summaries), "algorithms": {}}
    for algorithm, runs in grouped.items():
        measurements = {}
        values_by_label = {
            "best_validation_accuracy": [r["best_validation"]["accuracy"] for r in runs],
            "total_training_seconds": [r["total_training_seconds"] for r in runs],
            "best_epoch": [r["best_epoch"] for r in runs],
        }
        if all(r["test"] is not None for r in runs):
            values_by_label["test_accuracy"] = [r["test"]["accuracy"] for r in runs]
            values_by_label["test_macro_f1"] = [r["test"]["macro_f1"] for r in runs]
        for label, values in values_by_label.items():
            measurements[label] = {
                "mean": statistics.mean(values),
                "std": statistics.stdev(values) if len(values) > 1 else None,
            }
        aggregate["algorithms"][algorithm] = {
            "seeds": [r["seed"] for r in runs], "metrics": measurements,
        }
    path = output_dir / "metrics" / f"{experiment_name}_aggregate.json"
    path.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    return path


def run_one(algorithm: str, config: dict, loaders: tuple, device: torch.device,
            max_batches: int | None = None, evaluate_test: bool = True) -> dict:
    seed = config["experiment"]["seed"]
    set_seed(seed)
    train_loader, validation_loader, test_loader = loaders
    widths = config["model"]["hidden_dims"]
    lr = config["training"]["learning_rate"]
    if algorithm == "backprop":
        model = BackpropMLP(hidden_dims=widths).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        model = ForwardForwardMLP(
            hidden_dims=widths, threshold=config["forward_forward"]["threshold"],
            learning_rate=lr,
        ).to(device)
        generator = torch.Generator().manual_seed(seed + 2)
    parameter_count = sum(p.numel() for p in model.parameters())
    output_dir = Path(config["evaluation"]["output_dir"])
    metrics_dir = output_dir / "metrics"
    checkpoints_dir = output_dir / "checkpoints"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{algorithm}_{config['experiment']['name']}_seed{seed}"
    if max_batches is not None:
        run_id += f"_smoke{max_batches}"
    csv_path = metrics_dir / f"{run_id}.csv"
    rows = []
    best_accuracy = float("-inf")
    best_epoch = 0
    best_validation = None
    best_path = checkpoints_dir / f"{run_id}_best.pt"
    reset_cuda_peak(device)
    run_start = time.perf_counter()
    for epoch in range(1, config["training"]["epochs"] + 1):
        if algorithm == "backprop":
            training = train_bp_epoch(model, train_loader, optimizer, device, max_batches)
        else:
            training = train_ff_epoch(model, train_loader, device, generator, max_batches)
        validation = evaluate(model, validation_loader, device, max_batches)
        row = {
            "experiment_id": run_id, "algorithm": algorithm, "epoch": epoch,
            **training, "validation_accuracy": validation["accuracy"],
            "validation_macro_f1": validation["macro_f1"],
            **memory_snapshot(device), "learning_rate": lr, "seed": seed,
            "parameter_count": parameter_count, "device": str(device),
        }
        rows.append(row)
        if validation["accuracy"] > best_accuracy:
            best_accuracy = validation["accuracy"]
            best_epoch = epoch
            best_validation = validation
            save_checkpoint(best_path, model, config, epoch, algorithm,
                            optimizer if algorithm == "backprop" else None)
        print(f"{run_id} epoch {epoch}: val_acc={validation['accuracy']:.4f} "
              f"train_s={training['training_seconds']:.2f}", flush=True)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    save_checkpoint(checkpoints_dir / f"{run_id}_last.pt", model, config, len(rows), algorithm,
                    optimizer if algorithm == "backprop" else None)
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test = evaluate(model, test_loader, device, max_batches) if evaluate_test else None
    wall_seconds = time.perf_counter() - run_start
    summary = {
        "experiment_id": run_id, "algorithm": algorithm, "seed": seed,
        "device": str(device), "parameter_count": parameter_count,
        "best_epoch": best_epoch, "best_validation": best_validation,
        "last_validation": {"accuracy": rows[-1]["validation_accuracy"],
                            "macro_f1": rows[-1]["validation_macro_f1"]},
        "test": test, "total_training_seconds": sum(r["training_seconds"] for r in rows),
        "total_wall_seconds": wall_seconds,
        "best_checkpoint": str(best_path),
        "memory": memory_snapshot(device), "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "smoke_run": max_batches is not None,
    }
    (metrics_dir / f"{run_id}.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST BP vs Forward-Forward baseline")
    parser.add_argument("--config", default="configs/mnist.yaml")
    parser.add_argument("--algorithm", choices=("backprop", "forward-forward", "both"), default="both")
    parser.add_argument("--max-batches", type=int, default=None,
                        help="Limit train and evaluation batches for a quick smoke run")
    parser.add_argument("--epochs", type=int, default=None, help="Override configured epoch count")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Run each algorithm for these independent seeds")
    parser.add_argument("--experiment-name", default=None,
                        help="Use a new name to preserve existing result files")
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=None)
    parser.add_argument("--train-fraction", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--bp-learning-rate", type=float, default=None)
    parser.add_argument("--ff-learning-rate", type=float, default=None)
    parser.add_argument("--ff-threshold", type=float, default=None)
    parser.add_argument("--skip-test", action="store_true", help="For validation-only tuning")
    args = parser.parse_args()
    if args.max_batches is not None and args.max_batches <= 0:
        parser.error("--max-batches must be positive")
    if args.epochs is not None and args.epochs <= 0:
        parser.error("--epochs must be positive")
    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.hidden_dims is not None:
        if any(width <= 0 for width in args.hidden_dims):
            parser.error("--hidden-dims must be positive")
        config["model"]["hidden_dims"] = args.hidden_dims
    if args.train_fraction is not None:
        if not 0 < args.train_fraction <= 1:
            parser.error("--train-fraction must be in (0, 1]")
        config["dataset"]["train_fraction"] = args.train_fraction
    if args.learning_rate is not None:
        if args.learning_rate <= 0:
            parser.error("--learning-rate must be positive")
        config["training"]["learning_rate"] = args.learning_rate
    for label, rate in (("--bp-learning-rate", args.bp_learning_rate),
                        ("--ff-learning-rate", args.ff_learning_rate)):
        if rate is not None and rate <= 0:
            parser.error(f"{label} must be positive")
    if args.ff_threshold is not None:
        config["forward_forward"]["threshold"] = args.ff_threshold
    if args.experiment_name is not None:
        if not args.experiment_name.replace("_", "").replace("-", "").isalnum():
            parser.error("--experiment-name may contain letters, numbers, underscores and hyphens")
        config["experiment"]["name"] = args.experiment_name
    seeds = args.seeds if args.seeds is not None else [config["experiment"]["seed"]]
    if len(seeds) != len(set(seeds)):
        parser.error("--seeds must not contain duplicates")
    device = choose_device(config["training"]["device"])
    algorithms = ("backprop", "forward-forward") if args.algorithm == "both" else (args.algorithm,)
    summaries = []
    for seed in seeds:
        config["experiment"]["seed"] = seed
        for algorithm in algorithms:
            set_seed(seed)
            # Recreate the shuffled train sampler so both algorithms see the same order.
            loaders = make_loaders(config["dataset"], seed)
            run_config = copy.deepcopy(config)
            tuned_rate = (args.bp_learning_rate if algorithm == "backprop"
                          else args.ff_learning_rate)
            if tuned_rate is not None:
                run_config["training"]["learning_rate"] = tuned_rate
            summary = run_one(algorithm, run_config, loaders, device, args.max_batches,
                              evaluate_test=not args.skip_test)
            summaries.append(summary)
            print(json.dumps(summary, indent=2, default=str))
    if len(seeds) > 1:
        output_dir = Path(config["evaluation"]["output_dir"])
        path = summarize_runs(summaries, output_dir, config["experiment"]["name"])
        print(f"Aggregate results: {path}")


if __name__ == "__main__":
    main()
