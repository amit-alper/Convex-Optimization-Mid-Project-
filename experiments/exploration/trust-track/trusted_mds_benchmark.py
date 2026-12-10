"""Trust-track benchmark (was 03): do trusted_mds_lm and trust_recycle beat both baselines in the course
runner? Not the final solver; its benchmark is docs/benchmarks/final-4944b15/REPORT.md.

Process:
  1. pipelines.benchmark: five solvers, all 12 public instances, 5 s and 20 s, run exactly as graded
     (separate process, one CPU thread). About 25 minutes.
  2. Layouts: the two baselines and trusted_mds_lm on A_1, B_1, C_1, D_1 at 20 s, through the same
     course runner. About 4 minutes. Positions are saved so the figures can be redrawn.

    python -B experiments/exploration/trust-track/run.py --only trusted_mds_benchmark                    # both steps
    python -B experiments/exploration/trust-track/run.py --only trusted_mds_benchmark --skip-benchmark   # layouts only, reuse the table
    python -B experiments/exploration/trust-track/run.py --only trusted_mds_benchmark --plot-only
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    BUDGETS, ROOT, TEXT, benchmark_objectives, best_baseline, folder, grouped_bars, layout_panel, load,
    run_in_course_runner, save, solver_color, solver_name, titled_figure,
)

import numpy as np  # noqa: E402

from graph.agreement import residual_outliers  # noqa: E402

SOLVER_KEYS = ("mds_pgd", "levenberg_marquardt", "mds_lm", "trusted_mds_lm", "trust_recycle")
LAYOUT_KEYS = ("mds_pgd", "levenberg_marquardt", "trusted_mds_lm")
INSTANCES = [f"{kind}_{i}" for kind in "ABCD" for i in (1, 2, 3)]
LAYOUT_INSTANCES = ("A_1", "B_1", "C_1", "D_1")
SHAPES = {"A": "64 sensors, unit square", "B": "strip 10x longer than wide", "C": "U-shaped region around a hole",
          "D": "filled unit square"}


def run_benchmark(tables):
    output = tables / "benchmark.csv"
    if output.exists():
        output.unlink()
    command = [sys.executable, "-B", "-m", "pipelines.benchmark", *[f"solvers/{k}.py" for k in SOLVER_KEYS],
               "--run", "both", "--output", str(output)]
    with open(tables / "benchmark-terminal.txt", "w", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)


def run_layouts(tables):
    for name in LAYOUT_INSTANCES:
        arrays = {}
        for key in LAYOUT_KEYS:
            x, objective, status = run_in_course_runner(key, name, BUDGETS["long"])
            print(name, key, status, objective, flush=True)
            if x is not None:
                arrays[key] = x
                arrays[f"{key}_objective"] = np.array(objective)
        np.savez(tables / f"layout-{name}-20s.npz", **arrays)


def plot_ratios(figures):
    values = benchmark_objectives()
    fig, axes = titled_figure(
        "03  Objective relative to the best course baseline",
        "Process: pipelines.benchmark (course runner, one thread, as graded). Bars: objective / lower of the two "
        "baselines on the same instance and budget. Below 1 beats both baselines.",
        nrows=2, size=(13, 8))
    for ax, run in zip(axes[:, 0], ("short", "long")):
        series = [(solver_name(k), solver_color(k),
                   [values[(n, run, k)] / best_baseline(values, n, run) for n in INSTANCES]) for k in SOLVER_KEYS]
        grouped_bars(ax, INSTANCES, series, reference=1.0, reference_label="best baseline",
                     ylabel="objective / best baseline")
        ax.set_title(f"{BUDGETS[run]:g} s budget (bars cut at 1.45; LM from x0 on A is about 200x the best)",
                     loc="left", fontsize=10, color=TEXT)
        ax.set_ylim(0.85, 1.45)
        if run == "short":
            ax.get_legend().remove()
    save(fig, figures / "ratio-to-best-baseline.png", top=0.88)


def plot_layouts(tables, figures):
    for name in LAYOUT_INSTANCES:
        param = load(name)
        data = np.load(tables / f"layout-{name}-20s.npz")
        fig, axes = titled_figure(
            f"03  {name}: solution layouts at 20 s ({SHAPES[name[0]]})",
            "Process: each solver run once through the course runner at 20 s, positions projected as graded. "
            "Red: edges with |residual| above Huber delta (A: above 3 robust standard deviations). "
            "No ground truth: judge the shape, not the colors alone.",
            ncols=len(LAYOUT_KEYS), size=(15, 5.6))
        for ax, key in zip(axes[0], LAYOUT_KEYS):
            if key not in data:
                ax.set_title(f"{solver_name(key)}: failed", loc="left")
                continue
            x = data[key]
            layout_panel(ax, param, x, f"{solver_name(key)}\nobjective {float(data[f'{key}_objective']):.4g}",
                         highlight=residual_outliers(param, x), highlight_label="edges with large residual")
            if name.startswith("B"):
                ax.set_ylim(0.35, 0.65)                     # the strip is thin; zoom so its shape is visible
        axes[0, 0].legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, -0.08), ncols=3)
        save(fig, figures / f"layout-{name}-20s.png", top=0.86)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-benchmark", action="store_true", help="reuse tables/benchmark.csv")
    parser.add_argument("--plot-only", action="store_true", help="redraw figures from saved tables")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        if not args.skip_benchmark:
            run_benchmark(tables)
        run_layouts(tables)
    plot_ratios(figures)
    plot_layouts(tables, figures)


if __name__ == "__main__":
    main()
