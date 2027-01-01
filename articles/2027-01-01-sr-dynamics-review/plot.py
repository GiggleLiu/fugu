"""Plot signed conditional endpoint errors by isotope and archive suffix."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


INK = "#24282b"
SERIES = {"0": ("#245b65", "o"), "1": ("#9b5634", "^")}
ISOTOPES = {"87": "⁸⁷Sr", "88": "⁸⁸Sr"}


def plot(input_path, output_path):
    with open(input_path, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "svg.hashsalt": "sr-conditional-endpoint-error",
    })
    fig, axes = plt.subplots(
        1, 2, figsize=(174 / 25.4, 60 / 25.4), sharex=True, sharey=True
    )
    fig.subplots_adjust(left=0.104, right=0.984, bottom=0.220, top=0.778, wspace=0.14)

    for (isotope, title), ax in zip(ISOTOPES.items(), axes):
        for suffix, (color, marker) in SERIES.items():
            selected = [
                row for row in rows
                if row["isotope"] == isotope and row["suffix"] == suffix
            ]
            depths = [float(row["depth_Erec"]) for row in selected]
            errors = []
            for row in selected:
                observed = float(row["yg_last"])
                predicted = float(row["yg_pred_last"])
                errors.append(100 * (predicted - observed) / abs(observed))
            ax.scatter(
                depths, errors, s=24, marker=marker, edgecolors=color,
                facecolors="none", linewidths=1.05, zorder=3,
            )

        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=4)
        ax.set_xlabel("Recorded depth (recoil energies)", labelpad=5)
        ax.axhline(0, color=INK, linewidth=0.95, zorder=2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce2e3", linewidth=0.55)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#7a8386")
            ax.spines[side].set_linewidth(0.55)
        ax.tick_params(length=2.5, width=0.55, pad=3)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))

    axes[0].set_ylabel("Signed conditional endpoint error (%)", labelpad=6)
    handles = [
        Line2D(
            [], [], marker=marker, linestyle="none", markeredgecolor=color,
            markerfacecolor="none", markeredgewidth=1.05, markersize=4.9,
            label=f"Archive suffix {suffix}",
        )
        for suffix, (color, marker) in SERIES.items()
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.544, 0.975),
        ncols=2, frameon=False, handletextpad=0.35, columnspacing=1.8,
    )
    fig.savefig(output_path, format="svg", transparent=True, metadata={"Date": None})
    svg = Path(output_path)
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv")
    parser.add_argument("output_svg")
    args = parser.parse_args()
    plot(args.input_csv, args.output_svg)
