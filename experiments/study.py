"""Run validation-only architecture/data studies and Fashion-MNIST transfer."""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def variants_for(kind: str) -> list[tuple[str, list[str], dict]]:
    if kind == "depth":
        return [(f"depth_{depth}", ["--hidden-dims", *(["256"] * depth)],
                 {"hidden_layers": depth, "width": 256}) for depth in (2, 4, 8, 16)]
    if kind == "width":
        return [(f"width_{width}", ["--hidden-dims", str(width), str(width)],
                 {"hidden_layers": 2, "width": width}) for width in (64, 128, 256, 512, 1024)]
    if kind == "data":
        return [(f"data_{int(fraction * 100):03d}", ["--train-fraction", str(fraction)],
                 {"train_fraction": fraction}) for fraction in (0.05, 0.1, 0.25, 0.5, 1.0)]
    if kind == "fashion":
        return [("fashion_transfer", [], {"dataset": "FashionMNIST"})]
    raise ValueError(f"Unknown study: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run study variants with selected MNIST hyperparameters")
    parser.add_argument("--kind", choices=("depth", "width", "data", "fashion", "all"),
                        default="all")
    parser.add_argument("--epochs", type=int, default=15, help="Epochs for depth, width and data")
    parser.add_argument("--fashion-epochs", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tuning-report", type=Path,
                        default=Path("results/metrics/mnist_tuning_report.json"))
    args = parser.parse_args()
    if args.epochs < 1 or args.fashion_epochs < 1 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Epoch counts must be positive and seeds unique")
    tuning = json.loads(args.tuning_report.read_text(encoding="utf-8"))
    bp = tuning["algorithms"]["backprop"]["selected"]["candidate"]
    ff = tuning["algorithms"]["forward-forward"]["selected"]["candidate"]
    kinds = ("depth", "width", "data", "fashion") if args.kind == "all" else (args.kind,)
    for kind in kinds:
        outcomes = []
        for variant_name, extra, parameters in variants_for(kind):
            name = f"study_{variant_name}"
            aggregate_path = Path("results/metrics") / f"{name}_aggregate.json"
            if not (args.resume and aggregate_path.exists()):
                command = [
                    sys.executable, "run.py", "--config",
                    "configs/fashion_mnist.yaml" if kind == "fashion" else "configs/mnist.yaml",
                    "--algorithm", "both", "--seeds", *map(str, args.seeds),
                    "--experiment-name", name,
                    "--epochs", str(args.fashion_epochs if kind == "fashion" else args.epochs),
                    "--bp-learning-rate", str(bp["learning_rate"]),
                    "--ff-learning-rate", str(ff["learning_rate"]),
                    "--ff-threshold", str(ff["threshold"]), *extra,
                ]
                if kind != "fashion":
                    command.append("--skip-test")
                process = subprocess.run(command, capture_output=True, text=True, check=False)
                if process.returncode:
                    raise RuntimeError(f"Study {name} failed:\n{process.stderr}")
            aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
            algorithms = {}
            for algorithm, group in aggregate["algorithms"].items():
                seed = group["seeds"][0]
                run_summary = json.loads(
                    (Path("results/metrics") / f"{algorithm}_{name}_seed{seed}.json").read_text()
                )
                algorithms[algorithm] = {
                    "best_validation_accuracy": group["metrics"]["best_validation_accuracy"],
                    "test_accuracy": group["metrics"].get("test_accuracy"),
                    "total_training_seconds": group["metrics"]["total_training_seconds"],
                    "parameter_count": run_summary["parameter_count"],
                }
            outcomes.append({"name": name, "parameters": parameters, "algorithms": algorithms})
            print(f"{name}: BP {algorithms['backprop']['best_validation_accuracy']['mean']:.4f}, "
                  f"FF {algorithms['forward-forward']['best_validation_accuracy']['mean']:.4f}",
                  flush=True)
        report = {
            "kind": kind, "seeds": args.seeds,
            "epochs": args.fashion_epochs if kind == "fashion" else args.epochs,
            "dataset": "FashionMNIST" if kind == "fashion" else "MNIST",
            "hyperparameters": {"backprop": bp, "forward-forward": ff},
            "evaluation": "test only after training" if kind == "fashion" else "validation only",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "variants": outcomes,
        }
        output = Path("results/metrics") / f"study_{kind}_report.json"
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved: {output}")


if __name__ == "__main__":
    main()
