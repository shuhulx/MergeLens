"""Draw the README figure from the published CSV or a MergeLens series JSON."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK = "#243447"
TEAL = "#167565"
ORANGE = "#A64B23"


def load_series(path):
    report = json.loads(path.read_text())
    steps = [int(entry["label"].removeprefix("step")) for entry in report["checkpoints"]]
    values = {}
    for pair in report["comparisons"]:
        start, end = steps[pair["from_index"]], steps[pair["to_index"]]
        for name, group in {"checkpoint": pair["summary"], **pair["layers"]}.items():
            values[start, end, name] = group["normalized_l2"]
    return values


def plot(values, output):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#98A4AC",
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig, (overall, layers) = plt.subplots(2, figsize=(4.9, 5.8))
    fig.subplots_adjust(left=0.19, right=0.93, top=0.91, bottom=0.11, hspace=0.98)
    for ax in (overall, layers):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3)
        ax.set_ylabel("Relative L2")
        ax.grid(axis="y", color="#DFE4E8", linewidth=0.75)
        ax.set_axisbelow(True)

    pairs = [(1000, 2000), (2000, 3000), (1000, 3000)]
    heights = [values[start, end, "checkpoint"] for start, end in pairs]
    bars = overall.bar(range(3), heights, width=0.52, color=[TEAL, ORANGE, INK])
    overall.bar_label(bars, fmt="%.3f", padding=4, fontsize=11)
    overall.set_xticks(range(3), ["1k → 2k", "2k → 3k", "1k → 3k"])
    overall.set_ylim(0, 1.02)
    overall.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    overall.set_title("Whole checkpoint", loc="left", fontweight="bold", pad=10)

    blocks = range(6)
    for (start, end), color, marker, linestyle in zip(
        pairs[:2], (TEAL, ORANGE), ("o", "s"), ("-", "--"), strict=True
    ):
        distances = [values[start, end, f"gpt_neox.layers.{i}"] for i in blocks]
        layers.plot(
            blocks,
            distances,
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=1.8,
            label=f"{start // 1000}k → {end // 1000}k",
        )
    layers.set_ylim(0.25, 0.60)
    layers.set_yticks([0.3, 0.4, 0.5, 0.6])
    layers.set_xticks(blocks)
    layers.set_xlabel("Transformer block")
    layers.set_title("Changes by block", loc="left", fontweight="bold", pad=25)
    layers.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.00),
        ncol=2,
        borderaxespad=0,
        frameon=False,
        fontsize=10,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, help="Read a freshly generated series JSON")
    parser.add_argument("--output", type=Path, default=HERE / "checkpoint-distances.png")
    args = parser.parse_args()
    if args.series:
        measurements = load_series(args.series)
    else:
        with (HERE / "checkpoint-distances.csv").open(newline="") as stream:
            measurements = {
                (int(r["from_step"]), int(r["to_step"]), r["scope"]): float(r["relative_l2"])
                for r in csv.DictReader(stream)
            }
    plot(measurements, args.output)
