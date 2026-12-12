"""02 Weight sweep: do the weight floor, power, or number of recycling cycles matter?

Process: solvers/research/trust_recycle.py run in-process at 5 s on B_1, C_1, D_1, once per setting.
Objectives are divided by the best baseline at 5 s (from experiment 03, benchmark).

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --only weight_sweep   # about 1.5 minutes
    python -B experiments/graph-and-outliers/02-refinement-ablations/run.py --only weight_sweep --plot-only
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, MAGENTA, ORANGE, YELLOW, BUDGETS, benchmark_objectives, best_baseline, folder,
    grouped_bars, load, read_csv, save, titled_figure, write_csv,
)

import problem  # noqa: E402
import research.trust_recycle as trust_recycle  # noqa: E402
from refinement import recycle  # noqa: E402

INSTANCES = ("B_1", "C_1", "D_1")
SETTINGS = [  # (floor, power, cycles)
    (0.05, 1, 3), (0.05, 2, 3), (0.05, 4, 3), (0.01, 2, 3), (0.05, 2, 1), (0.05, 2, 6),
]
COLORS = (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, "#008a17")
FIELDS = ("floor", "power", "cycles", "instance", "objective")


def measure():
    rows = []
    defaults = (recycle.WEIGHT_FLOOR, recycle.WEIGHT_POWER)
    for floor, power, cycles in SETTINGS:
        recycle.WEIGHT_FLOOR, recycle.WEIGHT_POWER = floor, power
        for name in INSTANCES:
            param = load(name)
            x = trust_recycle.solve(param, BUDGETS["short"], cycles=cycles)
            rows.append({"floor": floor, "power": power, "cycles": cycles, "instance": name,
                         "objective": problem.objective(x, param)})
            print(rows[-1], flush=True)
    recycle.WEIGHT_FLOOR, recycle.WEIGHT_POWER = defaults
    return rows


def plot(rows, figures):
    baseline = benchmark_objectives()
    series = []
    for (floor, power, cycles), color in zip(SETTINGS, COLORS):
        values = []
        for name in INSTANCES:
            row = next(r for r in rows if r["instance"] == name and float(r["floor"]) == floor
                       and float(r["power"]) == power and int(r["cycles"]) == cycles)
            values.append(float(row["objective"]) / best_baseline(baseline, name, "short"))
        series.append((f"floor {floor}, power {power}, {cycles} cycles", color, values))
    fig, axes = titled_figure(
        "02  The weight shape barely changes the result",
        "Process: trust_recycle.py in-process at 5 s, one run per setting. Bars: objective / best course "
        "baseline at 5 s (below 1 beats both baselines). Weight w = floor + (1 - floor)(1 - score)^power.")
    grouped_bars(axes[0, 0], list(INSTANCES), series, reference=1.0, reference_label="best baseline",
                 ylabel="objective / best baseline")
    axes[0, 0].set_ylim(0.8, 1.3)
    save(fig, figures / "weight-sweep.png", top=0.82)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        write_csv(tables / "weight-sweep.csv", measure(), FIELDS)
    plot(read_csv(tables / "weight-sweep.csv"), figures)


if __name__ == "__main__":
    main()
