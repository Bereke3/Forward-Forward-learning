"""Plot validation curves and selected-checkpoint test accuracy across seeds."""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

cache_dir = Path(tempfile.gettempdir()) / "forward_forward_benchmark_plot_cache"
cache_dir.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot a completed multi-seed MNIST experiment")
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    root = Path(args.results_dir)
    aggregate_path = root / "metrics" / f"{args.experiment_name}_aggregate.json"
    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
    figure, (curves_ax, test_ax) = plt.subplots(1, 2, figsize=(11, 4.5))
    algorithms = aggregate["algorithms"]
    colors = {"backprop": "#2563eb", "forward-forward": "#ea580c"}
    test_means = []
    for index, (algorithm, group) in enumerate(algorithms.items()):
        curves = []
        for seed in group["seeds"]:
            path = root / "metrics" / f"{algorithm}_{args.experiment_name}_seed{seed}.csv"
            with path.open(newline="", encoding="utf-8") as stream:
                curves.append([float(row["validation_accuracy"]) for row in csv.DictReader(stream)])
        if len({len(curve) for curve in curves}) != 1:
            raise ValueError(f"Epoch counts differ for {algorithm}")
        values = np.asarray(curves)
        epochs = np.arange(1, values.shape[1] + 1)
        mean = values.mean(axis=0)
        std = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
        color = colors.get(algorithm, f"C{index}")
        curves_ax.plot(epochs, 100 * mean, color=color, label=algorithm)
        curves_ax.fill_between(epochs, 100 * (mean - std), 100 * (mean + std),
                               color=color, alpha=0.16)
        test = group["metrics"]["test_accuracy"]
        test_means.append(100 * test["mean"])
        test_ax.errorbar(index, 100 * test["mean"], yerr=100 * (test["std"] or 0),
                         fmt="o", color=color, capsize=5, markersize=8)
    curves_ax.set(xlabel="Epoch", ylabel="Validation accuracy (%)", title="Mean ± sample SD")
    curves_ax.legend()
    curves_ax.grid(alpha=0.2)
    test_ax.set(xlabel="Algorithm", ylabel="Test accuracy (%)",
                title="Best validation checkpoint")
    test_ax.set_xticks(range(len(algorithms)), list(algorithms))
    test_ax.set_ylim(max(0, min(test_means) - 3), min(100, max(test_means) + 3))
    test_ax.grid(axis="y", alpha=0.2)
    dataset_label = "Fashion-MNIST" if "fashion" in args.experiment_name.lower() else "MNIST"
    figure.suptitle(f"{dataset_label} · {args.experiment_name} · "
                    f"{len(next(iter(algorithms.values()))['seeds'])} seeds")
    figure.tight_layout()
    output = root / "figures" / f"{args.experiment_name}_comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
