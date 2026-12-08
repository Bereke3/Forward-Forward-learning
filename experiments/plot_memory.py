"""Plot isolated-process peak RSS against network depth."""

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
    parser = argparse.ArgumentParser(description="Plot a completed memory depth benchmark")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = json.loads(args.input.read_text(encoding="utf-8"))
    depths = sorted(int(depth) for depth in report["summary_by_depth"])
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = {"backprop": "#2563eb", "forward-forward": "#ea580c"}
    first_group = report["summary_by_depth"][str(depths[0])]
    for index, algorithm in enumerate(first_group):
        color = colors.get(algorithm, f"C{index}")
        for axis, key, title in (
            (axes[0], "peak_process_rss_mb", "Full process peak RSS"),
            (axes[1], "peak_growth_during_training_mb", "High-water growth during training"),
        ):
            measurements = [report["summary_by_depth"][str(depth)][algorithm]["metrics"][key]
                            for depth in depths]
            axis.errorbar(
                depths, [item["mean"] for item in measurements],
                yerr=[item["std"] or 0 for item in measurements],
                marker="o", capsize=4, color=color, label=algorithm,
            )
            axis.set(xlabel="Hidden layers", ylabel="MiB", title=title)
            axis.set_xticks(depths)
            axis.grid(alpha=0.2)
    axes[0].legend()
    first_algorithm = next(iter(first_group.values()))
    figure.suptitle(f"MNIST memory · {report['device']} · width {report['width']} · "
                    f"{len(first_algorithm['seeds'])} seeds")
    figure.tight_layout()
    output = args.output or args.input.parent.parent / "figures" / f"{args.input.stem}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
