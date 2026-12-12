"""01 Outlier ensemble: do several detectors catch more wrong edges than one?

    python -B experiments/graph-and-outliers/01-graph-and-outliers/run.py --only outlier_ensemble              # a few seconds
    python -B experiments/graph-and-outliers/01-graph-and-outliers/run.py --only outlier_ensemble --plot-only
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, MAGENTA, ORANGE, PUBLIC, TEXT, folder, grouped_bars, load, read_csv, save, style,
    titled_figure, write_csv,
)

import numpy as np  # noqa: E402

from outliers.context import EdgeContext  # noqa: E402
from outliers.ensemble import SUSPECT, TRUSTED, UNCERTAIN, score_edges  # noqa: E402
from outliers.length_detectors import estimate_range  # noqa: E402
from experiments.pipelines.outlier_report import report  # noqa: E402

INSTANCES = [f"{kind}_{i}" for kind in "ABCD" for i in (1, 2, 3)]
DETECTORS = ("triangle_violation", "triangle_blame", "beyond_range")
FIELDS = ("instance", "range_R", "too_long", "trusted", "uncertain", "suspect") + tuple(
    f"hit_{name}" for name in DETECTORS + ("ensemble",))
CATEGORY_COLORS = {TRUSTED: "#a9cdf5", UNCERTAIN: "#5b9be6", SUSPECT: "#1b4f8f"}   # one hue, light to dark


def measure():
    rows = []
    for name in INSTANCES:
        param = load(name)
        scores = score_edges(EdgeContext(param), list(DETECTORS))
        radius = estimate_range(param.dist)
        long = param.dist > radius
        categories = scores.categories()
        row = {"instance": name, "range_R": radius, "too_long": float(long.mean()),
               "trusted": float(np.mean(categories == TRUSTED)), "uncertain": float(np.mean(categories == UNCERTAIN)),
               "suspect": float(np.mean(categories == SUSPECT))}
        columns = {d: scores.column(d) for d in DETECTORS}
        columns["ensemble"] = scores.combined
        for key, column in columns.items():
            hits = column[long]
            row[f"hit_{key}"] = float(np.mean(np.nan_to_num(hits) >= 0.5)) if long.any() else ""
        rows.append(row)
    return rows


def plot_lengths(figures):
    fig, axes = titled_figure(
        "01  Measured edge lengths, colored by the ensemble's verdict",
        "Process: score_edges with the three graph detectors on each instance (no solver). Dashed line: "
        "estimated radio range R; correct distances cannot exceed it, wrong ones spread to about 2R.",
        ncols=4, size=(14, 4.2))
    for ax, name in zip(axes[0], ("A_1", "B_1", "C_1", "D_1")):
        param = load(name)
        categories = score_edges(EdgeContext(param), list(DETECTORS)).categories()
        bins = np.linspace(0, param.dist.max(), 40)
        stacks = [param.dist[categories == k] for k in (TRUSTED, UNCERTAIN, SUSPECT)]
        ax.hist(stacks, bins=bins, stacked=True, color=[CATEGORY_COLORS[k] for k in (TRUSTED, UNCERTAIN, SUSPECT)],
                label=["trusted", "uncertain", "suspect"], edgecolor="white", linewidth=0.5, zorder=2)
        ax.axvline(estimate_range(param.dist), color=TEXT, linestyle="--", linewidth=1)
        ax.set_title(name, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("measured distance")
        style(ax)
    axes[0, 0].set_ylabel("edges")
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    save(fig, figures / "edge-lengths.png")


def plot_hits(rows, figures):
    rows = [r for r in rows if not r["instance"].startswith("A")]
    names = [r["instance"] for r in rows]
    labels = {"triangle_violation": ("triangle_violation", BLUE), "triangle_blame": ("triangle_blame", ORANGE),
              "beyond_range": ("beyond_range (by construction)", AQUA), "ensemble": ("ensemble", MAGENTA)}
    fig, axes = titled_figure(
        "01  The ensemble catches more of the clearly wrong edges",
        "Process: on edges longer than R (almost surely wrong), the share each detector scores >= 0.5. "
        "This is a recall check that needs no ground truth. A has no such edges.")
    grouped_bars(axes[0, 0], names, [
        (labels[key][0], labels[key][1], [float(r[f"hit_{key}"]) * 100 for r in rows])
        for key in DETECTORS + ("ensemble",)], ylabel="% of too-long edges scored >= 0.5")
    save(fig, figures / "too-long-recall.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        write_csv(tables / "detectors.csv", measure(), FIELDS)
        (tables / "outlier-report.md").write_text(report([PUBLIC / f"{n}.npz" for n in INSTANCES]), encoding="utf-8")
    plot_lengths(figures)
    plot_hits(read_csv(tables / "detectors.csv"), figures)


if __name__ == "__main__":
    main()
