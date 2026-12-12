"""02 Edge pruning: does removing suspect edges during the optimization help, without the trusted start?

Process: in-process at 5 s on all B-D instances. Two starts (the course x0, and the baseline MDS),
and three pipelines from each, every one returning its best stage by the official objective:
  plain         LM on the official objective from the start (the control)
  prune once    remove suspect edges (graph detectors) -> LM on the kept edges -> official polish
  prune+refine  3 rounds: LM on kept edges, re-score with residuals, prune again -> official polish
The start's own time counts in the budget. Objectives are divided by the best course baseline at
5 s (from experiment 03, benchmark).

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --only edge_pruning   # about 5 minutes
    python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --only edge_pruning --plot-only
"""

import argparse
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    BUDGETS, MAGENTA, benchmark_objectives, best_baseline, folder, grouped_bars, load, read_csv,
    save, solver_color, titled_figure, write_csv,
)

import problem  # noqa: E402
from initialization.baseline_initialization import from_x0, mds_start  # noqa: E402
from optimizers.edge_weighted_lm import run_weighted_lm  # noqa: E402
from refinement.prune import edge_scores, keep_mask, prune_refine  # noqa: E402

INSTANCES = [f"{kind}_{i}" for kind in "BCD" for i in (1, 2, 3)]
STARTS = {
    "x0": ("course x0", lambda p, deadline: from_x0(p)),
    "mds": ("baseline MDS", lambda p, deadline: mds_start(p, deadline=deadline)),
}
PIPELINES = {"plain": "plain LM", "prune_once": "prune once", "prune_refine": "prune + refine"}
PLAIN_COLOR = {"x0": solver_color("levenberg_marquardt"), "mds": solver_color("mds_lm")}
PRUNE_COLORS = {"prune_once": "#6a4ce2", "prune_refine": MAGENTA}
FIELDS = ("instance", "start", "pipeline", "objective", "removed_share")
MDS_SHARE = 0.8


def run(param, start, pipeline, budget):
    started = perf_counter()
    deadline = started + 0.9 * budget
    x = STARTS[start][1](param, started + MDS_SHARE * budget)
    if pipeline == "plain":
        stages = [x, run_weighted_lm(param, deadline - perf_counter(), x0=x)]
    else:
        refine = pipeline == "prune_refine"
        stages = [x] + [s for _, s in prune_refine(param, x, deadline, rounds=3 if refine else 1,
                                                   rescore=refine)]
    return min(stages, key=lambda s: problem.objective(s, param))


def measure():
    budget = BUDGETS["short"]
    rows = []
    for name in INSTANCES:
        param = load(name)
        removed = 1.0 - keep_mask(param, edge_scores(param)).mean()
        for start in STARTS:
            for pipeline in PIPELINES:
                x = run(param, start, pipeline, budget)
                rows.append({"instance": name, "start": start, "pipeline": pipeline,
                             "objective": problem.objective(x, param),
                             "removed_share": 0.0 if pipeline == "plain" else removed})
                print(rows[-1], flush=True)
    return rows


def plot(rows, figures):
    baseline = benchmark_objectives()
    fig, axes = titled_figure(
        "02  Removing suspect edges during the optimization, from the x0 and MDS starts",
        "Process: in-process at 5 s; each pipeline returns its best stage by the official objective. "
        "Prune = drop edges with ensemble score >= 0.7 (each sensor keeps >= 3), LM on the rest, then "
        "the official polish; refine re-scores with residuals for 3 rounds. "
        "Bars: objective / best course baseline at 5 s (below 1 beats both baselines).",
        nrows=2, size=(12, 8.2))
    for ax, (start, (start_label, _)) in zip(axes[:, 0], STARTS.items()):
        series = []
        for pipeline, label in PIPELINES.items():
            values = [float(next(r["objective"] for r in rows if r["instance"] == n
                                 and r["start"] == start and r["pipeline"] == pipeline))
                      / best_baseline(baseline, n, "short") for n in INSTANCES]
            color = PLAIN_COLOR[start] if pipeline == "plain" else PRUNE_COLORS[pipeline]
            series.append((f"{start_label} -> {label}", color, values))
        grouped_bars(ax, INSTANCES, series, reference=1.0, reference_label="best baseline",
                     ylabel="objective / best baseline")
        ax.set_title(f"Start: {start_label}", loc="left", fontsize=10.5)
        ax.set_ylim(0.8, 1.5)
        width = 0.8 / len(series)
        for index, (_, _, values) in enumerate(series):      # label bars cut off by the axis
            for group, value in enumerate(values):
                if value > 1.5:
                    ax.text(group + (index - 1) * width, 1.47, f"{value:.2f}", ha="center", va="top",
                            fontsize=8, color="#191919", rotation=90)
    save(fig, figures / "pruning.png", top=0.86)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        write_csv(tables / "pruning.csv", measure(), FIELDS)
    plot(read_csv(tables / "pruning.csv"), figures)


if __name__ == "__main__":
    main()
