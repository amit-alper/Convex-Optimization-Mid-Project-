"""04 Type A: is our solution already the best attainable, or is there room to improve?

Process, per A instance (64 sensors, squared loss, 1% noise, no wrong distances):
  1. Ours: solvers/research/trusted_mds_lm.py at 5 s (in-process).
  2. 300 random starts in the box, each LM (optimizers/edge_weighted_lm.py, no weights) for 0.3 s.
  3. Noise-level reference: 0.5 * mean((0.01 d)^2) * (m - 2 * free) / m, the expected objective
     at the least-squares fit when each distance has 1% relative noise (m edges, 2 coordinates per
     free sensor). It needs no ground truth, only the stated noise level.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/04-a-optimality/run.py   # about 3 minutes
    python -B experiments/validation/04-a-optimality/run.py --plot-only
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, TEXT, TEXT_2, folder, load, read_csv, save, solver_color, style, titled_figure, write_csv,
)

import numpy as np  # noqa: E402

import problem  # noqa: E402
import research.trusted_mds_lm as trusted_mds_lm  # noqa: E402
from core.derivatives import Model  # noqa: E402
from optimizers.edge_weighted_lm import run_weighted_lm  # noqa: E402

INSTANCES = ("A_1", "A_2", "A_3")
STARTS = 300
NOISE = 0.01     # handout: 1% noise on type A


def measure(tables):
    summary, finals = [], []
    for name in INSTANCES:
        param = load(name)
        ours = trusted_mds_lm.solver(param, 5.0)
        ours_value = problem.objective(ours, param)
        rng = np.random.default_rng(0)
        for start in range(STARTS):
            x = run_weighted_lm(param, 0.3, x0=problem.project(rng.random((param.n, param.q)), param))
            finals.append({"instance": name, "start": start, "objective": problem.objective(x, param)})
        values = np.array([f["objective"] for f in finals if f["instance"] == name])
        m, free = len(param.edges), len(param.free)
        reference = 0.5 * np.mean((NOISE * param.dist) ** 2) * (m - 2 * free) / m
        summary.append({
            "instance": name, "ours": ours_value, "best_of_random": float(values.min()),
            "share_random_reaching_ours": float(np.mean(values <= ours_value * 1.001)),
            "median_random": float(np.median(values)), "noise_reference": reference,
            "max_abs_gradient_at_ours": float(np.abs(Model(param).gradient(ours)).max()),
        })
        print(summary[-1], flush=True)
    write_csv(tables / "random-starts.csv", finals, ("instance", "start", "objective"))
    return summary


def plot(summary, tables, figures):
    finals = read_csv(tables / "random-starts.csv")
    fig, axes = titled_figure(
        "04  Type A: our solution equals the best of 300 random restarts",
        f"Process: {STARTS} random starts, each LM for 0.3 s; ours = trusted_mds_lm.py at 5 s. "
        "Dashed: expected objective from 1% distance noise alone (no ground truth needed).",
        ncols=3, size=(14, 4.4))
    for ax, row in zip(axes[0], summary):
        values = np.array([float(f["objective"]) for f in finals if f["instance"] == row["instance"]])
        bins = np.logspace(np.log10(values.min() * 0.8), np.log10(values.max() * 1.2), 40)
        ax.hist(values, bins=bins, color=AQUA, edgecolor="white", linewidth=0.5, zorder=2,
                label="LM from a random start")
        ax.axvline(float(row["ours"]), color=solver_color("trusted_mds_lm"), linewidth=2,
                   label="ours (trusted MDS + LM)")
        ax.axvline(float(row["noise_reference"]), color=TEXT, linewidth=1, linestyle="--",
                   label="1% noise reference")
        ax.set_xscale("log")
        ax.set_title(f"{row['instance']}: {float(row['share_random_reaching_ours']):.0%} of random starts reach ours",
                     loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("final objective (log scale)")
        style(ax)
    axes[0, 0].set_ylabel("random starts")
    axes[0, 0].legend(frameon=False, fontsize=8.5, loc="upper center")
    save(fig, figures / "random-restarts.png", top=0.86)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    fields = ("instance", "ours", "best_of_random", "share_random_reaching_ours", "median_random",
              "noise_reference", "max_abs_gradient_at_ours")
    if not args.plot_only:
        write_csv(tables / "summary.csv", measure(tables), fields)
    plot(read_csv(tables / "summary.csv"), tables, figures)


if __name__ == "__main__":
    main()
