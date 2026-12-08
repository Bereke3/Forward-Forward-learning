"""Equal-trial validation-only pilot search for MNIST hyperparameters."""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


BP_CANDIDATES = [{"learning_rate": lr} for lr in (0.0001, 0.0003, 0.001, 0.003, 0.005, 0.01)]
FF_CANDIDATES = [
    {"learning_rate": lr, "threshold": threshold}
    for lr in (0.0003, 0.001, 0.003)
    for threshold in (0.2, 0.5)
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Validation-only MNIST pilot tuning")
    parser.add_argument("--config", default="configs/mnist.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--resume", action="store_true", help="Reuse completed candidate summaries")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    trials = {"backprop": BP_CANDIDATES, "forward-forward": FF_CANDIDATES}
    results = {}
    for algorithm, candidates in trials.items():
        completed_trials = []
        for index, candidate in enumerate(candidates):
            name = f"mnist_tune_{algorithm.replace('-', '_')}_{index:02d}"
            run_id = f"{algorithm}_{name}_seed{args.seed}"
            summary_path = Path("results/metrics") / f"{run_id}.json"
            if args.resume and summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if summary["test"] is not None:
                    raise ValueError(f"Tuning result unexpectedly contains test evaluation: {summary_path}")
            else:
                command = [
                    sys.executable, "run.py", "--config", args.config,
                    "--algorithm", algorithm, "--seeds", str(args.seed),
                    "--epochs", str(args.epochs), "--experiment-name", name,
                    "--learning-rate", str(candidate["learning_rate"]), "--skip-test",
                ]
                if algorithm == "forward-forward":
                    command.extend(("--ff-threshold", str(candidate["threshold"])))
                process = subprocess.run(command, capture_output=True, text=True, check=False)
                if process.returncode:
                    raise RuntimeError(f"Tuning trial {name} failed:\n{process.stderr}")
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            completed_trials.append({
                "candidate": candidate, "experiment_name": name,
                "best_validation_accuracy": summary["best_validation"]["accuracy"],
                "best_epoch": summary["best_epoch"],
                "training_seconds": summary["total_training_seconds"],
                "device": summary["device"],
            })
            print(f"{algorithm} {candidate}: val={summary['best_validation']['accuracy']:.4f}", flush=True)
        selected = max(completed_trials, key=lambda trial: trial["best_validation_accuracy"])
        results[algorithm] = {"trials": completed_trials, "selected": selected}
    report = {
        "dataset": "MNIST", "seed": args.seed, "epochs_per_trial": args.epochs,
        "trials_per_algorithm": len(BP_CANDIDATES),
        "selection_rule": "Highest best validation accuracy; test set was not evaluated",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "algorithms": results,
    }
    output = Path("results/metrics/mnist_tuning_report.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
