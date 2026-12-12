"""07 Measurement model: what do the public distances say about how the instances were made?

Truth-free (no solver, no positions). Two steps:
  1. distances   histogram of d / R_hat per instance, with R_hat = max(d) / 2 (max(d) on A, which
                 has no wrong distances). Measures the radio
                 range, delta / R_hat, the share of distances beyond 1.1 R_hat (only wrong distances
                 reach there), the wrong rate that share implies if wrong distances are uniform on
                 [0, 2R], and how flat that tail is.
  2. regions     mean degree of a disk graph with radius R_hat, n uniform points in candidate
                 regions, against each public instance's mean degree. A matching region has the
                 right area and boundary.

    python -B experiments/validation/07-synthetic-data/run.py --only measurement_model              # under a minute
    python -B experiments/validation/07-synthetic-data/run.py --only measurement_model --plot-only
"""

import argparse
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    BLUE, ORANGE, TEXT_2, folder, load, read_csv, save, style, titled_figure, write_csv,
)

import numpy as np  # noqa: E402

from outliers.length_detectors import estimate_range  # noqa: E402
from experiments.pipelines.synthetic import mean_degree, sample_points, square_region, strip_region, u_region  # noqa: E402

INSTANCES = [f"{kind}_{i}" for kind in "ABCD" for i in (1, 2, 3)]
STATED_WRONG = {"A": 0.0, "B": 0.30, "C": 0.30, "D": 0.40}       # handout
TAIL_FROM = 1.1                                                    # in units of R_hat
SEEDS = (0, 1, 2)

# candidate regions per family: label -> inside function
CANDIDATES = {
    "A": {"square": square_region},
    "B": {f"strip width {w}": partial(strip_region, width=w) for w in (0.08, 0.09, 0.10)},
    "C": {f"U hole x {hx[0]:.2f}-{hx[1]:.2f}, from y {hb:.2f}": partial(u_region, hole_x=hx, hole_bottom=hb)
          for hx, hb in (((0.35, 0.65), 0.3), ((1 / 3, 2 / 3), 1 / 3), ((0.3, 0.7), 0.3), ((0.25, 0.75), 0.3))},
    "D": {"square": square_region},
}

DIST_FIELDS = ("instance", "n", "edges", "mean_degree", "max_d", "R_hat", "R_histogram_drop", "delta",
               "delta_over_R_hat", "tail_share", "implied_wrong_rate", "stated_wrong_rate", "tail_cv")
REGION_FIELDS = ("instance", "region", "public_degree", "simulated_degree", "relative_gap")


def range_estimate(param):
    """R_hat: half the longest distance when wrong distances (uniform to 2R) exist, else the longest."""
    return param.dist.max() / 2 if param.loss == "huber" else param.dist.max()


def distance_row(name):
    param = load(name)
    d = param.dist
    r_hat = range_estimate(param)
    tail = d > TAIL_FROM * r_hat
    # uniform[0, 2R] wrong distances: a share (2 - TAIL_FROM) / 2 of them lands in the tail
    implied = tail.mean() / ((2 - TAIL_FROM) / 2)
    counts, _ = np.histogram(d[tail], bins=9, range=(TAIL_FROM * r_hat, 2 * r_hat))
    return {"instance": name, "n": param.n, "edges": len(d), "mean_degree": 2 * len(d) / param.n,
            "max_d": d.max(), "R_hat": r_hat, "R_histogram_drop": estimate_range(d), "delta": param.delta,
            "delta_over_R_hat": param.delta / r_hat, "tail_share": tail.mean(),
            "implied_wrong_rate": implied, "stated_wrong_rate": STATED_WRONG[name[0]],
            "tail_cv": counts.std() / counts.mean() if counts.sum() else ""}


def region_rows(name, r_hat):
    param = load(name)
    public = 2 * len(param.edges) / param.n
    rows = []
    for label, inside in CANDIDATES[name[0]].items():
        simulated = np.mean([mean_degree(sample_points(inside, param.n, np.random.default_rng(s)), r_hat)
                             for s in SEEDS])
        rows.append({"instance": name, "region": label, "public_degree": public,
                     "simulated_degree": simulated, "relative_gap": simulated / public - 1})
    return rows


def plot_histograms(figures):
    fig, axes = titled_figure(
        "07  Measured distances of the public instances, in units of the radio range R_hat",
        "Process: histogram of every measured distance (no solver); R_hat = max(d) / 2 (A: max(d)). "
        "Correct distances rise like a disk graph's lengths up to R; wrong ones form a flat floor out to 2R.",
        ncols=4, size=(14, 4.2))
    for ax, name in zip(axes[0], ("A_1", "B_1", "C_1", "D_1")):
        param = load(name)
        d, r_hat = param.dist, range_estimate(param)
        ax.hist(d / r_hat, bins=40, range=(0, 2), color=BLUE, zorder=2)
        ax.axvline(1.0, color=ORANGE, linestyle="--", linewidth=1.2, zorder=3)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("d / R_hat")
        style(ax)
    axes[0][0].set_ylabel("edges")
    axes[0][0].annotate("R_hat", (1.0, 0), xytext=(4, 4), textcoords="offset points", color=TEXT_2, fontsize=8)
    save(fig, figures / "distance-histograms.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        rows = [distance_row(name) for name in INSTANCES]
        write_csv(tables / "distances.csv", rows, DIST_FIELDS)
        regions = [r for row in rows for r in region_rows(row["instance"], row["R_hat"])]
        write_csv(tables / "regions.csv", regions, REGION_FIELDS)
    for row in read_csv(tables / "distances.csv"):
        print(f"{row['instance']}: R_hat {float(row['R_hat']):.4f}  delta/R_hat {float(row['delta_over_R_hat']):.4f}"
              f"  implied wrong {float(row['implied_wrong_rate']):.3f} (stated {row['stated_wrong_rate']})"
              f"  tail cv {row['tail_cv'] and f'{float(row['tail_cv']):.2f}'}")
    for row in read_csv(tables / "regions.csv"):
        print(f"{row['instance']}  {row['region']:<34} public {float(row['public_degree']):5.1f}"
              f"  simulated {float(row['simulated_degree']):5.1f}  gap {100 * float(row['relative_gap']):+5.1f}%")
    plot_histograms(figures)


if __name__ == "__main__":
    main()
