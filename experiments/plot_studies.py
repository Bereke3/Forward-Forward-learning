"""Plot validation accuracy across depth, width, or data-fraction variants."""

import argparse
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot a completed validation study")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    kind = report["kind"]
    if kind not in ("depth", "width", "data"):
        parser.error("--report must contain depth, width, or data study")
    key = {"depth": "hidden_layers", "width": "width", "data": "train_fraction"}[kind]
    variants = sorted(report["variants"], key=lambda item: item["parameters"][key])
    x = [variant["parameters"][key] for variant in variants]
    if kind == "data":
        x = [100 * value for value in x]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    colors = {"backprop": "#2563eb", "forward-forward": "#ea580c"}
    for algorithm, color in colors.items():
        values = [variant["algorithms"][algorithm]["best_validation_accuracy"]
                  for variant in variants]
        axis.errorbar(x, [100 * value["mean"] for value in values],
                      yerr=[100 * (value["std"] or 0) for value in values],
                      color=color, marker="o", capsize=4, label=algorithm)
    if kind == "width":
        axis.set_xscale("log", base=2)
    elif kind == "data":
        axis.set_xscale("log")
    axis.set_xticks(x, labels=[str(int(value)) if kind == "data" else str(value) for value in x])
    axis.set_xlabel({"depth": "Hidden layers", "width": "Neurons per layer",
                     "data": "Training data (%)"}[kind])
    axis.set_ylabel("Best validation accuracy (%)")
    axis.set_title(f"MNIST {kind} · {report['epochs']} epochs · {len(report['seeds'])} seeds")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    output = args.output or args.report.parent.parent / "figures" / f"study_{kind}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
