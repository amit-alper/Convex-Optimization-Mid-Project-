"""02 Recycling ablation: is the gain from the trusted start or from the weighted cycles?

Process: four pipelines in-process at 5 s on all B-D instances, each returning its best stage
by the official objective:
  (a) baseline MDS -> LM            = solvers/research/mds_lm.py
  (b) trusted MDS -> LM             = solvers/research/trusted_mds_lm.py
  (c) trusted MDS -> 3 weighted cycles -> LM   = solvers/research/trust_recycle.py
  (d) random x0 -> 3 weighted cycles -> LM
Objectives are divided by the best baseline at 5 s (from experiment 03, benchmark).

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --only recycling   # about 3 minutes
    python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --only recycling --plot-only
"""

import argparse
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    BUDGETS, benchmark_objectives, best_baseline, folder, grouped_bars, load, read_csv, save,
    solver_color, titled_figure, write_csv,
)

import research.mds_lm as mds_lm  # noqa: E402
import problem  # noqa: E402
import research.trust_recycle as trust_recycle  # noqa: E402
from initialization.baseline_initialization import from_x0  # noqa: E402
from refinement.recycle import edge_weights, recycle  # noqa: E402

INSTANCES = [f"{kind}_{i}" for kind in "BCD" for i in (1, 2, 3)]
PIPELINES = {
    "a_mds_lm": ("(a) baseline MDS -> LM", solver_color("mds_lm")),
    "b_trusted_mds_lm": ("(b) trusted MDS -> LM", solver_color("trusted_mds_lm")),
    "c_trusted_mds_recycle": ("(c) trusted MDS -> weighted cycles -> LM", solver_color("trust_recycle")),
    "d_x0_recycle": ("(d) random x0 -> weighted cycles -> LM", "#6a4ce2"),
}
FIELDS = ("instance", "pipeline", "objective")


def x0_recycle(param, budget):
    started = perf_counter()
    x = from_x0(param)
    stages = [x] + [s for _, s in recycle(param, x, started + 0.9 * budget, edge_weights(param))]
    return min(stages, key=lambda s: problem.objective(s, param))


def measure():
    budget = BUDGETS["short"]
    runs = {
        "a_mds_lm": lambda p: mds_lm.solve(p, budget),
        "b_trusted_mds_lm": lambda p: trust_recycle.solve(p, budget, cycles=0),
        "c_trusted_mds_recycle": lambda p: trust_recycle.solve(p, budget),
        "d_x0_recycle": lambda p: x0_recycle(p, budget),
    }
    rows = []
    for name in INSTANCES:
        param = load(name)
        for key, run in runs.items():
            rows.append({"instance": name, "pipeline": key, "objective": problem.objective(run(param), param)})
            print(rows[-1], flush=True)
    return rows


def plot(rows, figures):
    baseline = benchmark_objectives()
    series = []
    for key, (label, color) in PIPELINES.items():
        values = [float(next(r["objective"] for r in rows if r["instance"] == n and r["pipeline"] == key))
                  / best_baseline(baseline, n, "short") for n in INSTANCES]
        series.append((label, color, values))
    fig, axes = titled_figure(
        "02  The trusted start helps; the weighted cycles do not",
        "Process: four pipelines in-process at 5 s, each returning its best stage by the official objective. "
        "Bars: objective / best course baseline at 5 s (below 1 beats both baselines).",
        size=(12, 4.8))
    grouped_bars(axes[0, 0], INSTANCES, series, reference=1.0, reference_label="best baseline",
                 ylabel="objective / best baseline")
    axes[0, 0].set_ylim(0.8, 1.5)
    save(fig, figures / "components.png", top=0.82)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        write_csv(tables / "components.csv", measure(), FIELDS)
    plot(read_csv(tables / "components.csv"), figures)


if __name__ == "__main__":
    main()
