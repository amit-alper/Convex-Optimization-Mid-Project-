"""Plot the best feasible objective offered by each polishing method."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


COLORS = {"BB-PGD": "#356181", "weighted LM": "#826033", "L-BFGS-B": "#127872"}


def load_offers(path):
    grouped = defaultdict(list)
    with path.open() as source:
        for row in csv.DictReader(source):
            if row["in_budget"] == "True":
                case = (row["instance"], int(row["budget_s"]), row["method"])
                grouped[case].append((float(row["elapsed_s"]), float(row["best_offered"])))
    return grouped


def draw(ax, grouped, name, limit):
    for method, color in COLORS.items():
        points = grouped[name, limit, method]
        baseline = points[0][1]
        seconds = [0.0, *(time for time, _ in points), limit]
        improvement = [0.0, *(100 * (baseline - score) / baseline for _, score in points)]
        ax.step(seconds, [*improvement, improvement[-1]], where="post", label=method,
                linewidth=1.65, color=color)
        ax.scatter(points[-1][0], improvement[-1], s=16, color=color, zorder=3)
    ax.set(xlim=(0, limit), title=f"{name} · {limit} s")
    ax.grid(alpha=0.22)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    grouped = load_offers(args.results / "polish-offers.csv")

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for row, limit in enumerate((1, 15)):
        for column, name in enumerate(("B_1", "C_1", "D_1")):
            draw(axes[row, column], grouped, name, limit)
    fig.supxlabel("Elapsed polishing time (s)")
    fig.supylabel("Objective reduction from the saved handoff (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
    fig.savefig(args.results / "polish-convergence.png", dpi=160)

    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    draw(ax, grouped, "C_1", 60)
    ax.set(xlabel="Elapsed polishing time (s)", ylabel="Objective reduction from handoff (%)")
    ax.legend(loc="center right", frameon=False)
    fig.savefig(args.results / "C_1-convergence-60s.png", dpi=160)


if __name__ == "__main__":
    main()
