"""Objective against time for several solvers on the public instances: traces -> CSV -> plot.

    python -B -m experiments.pipelines.objective_vs_time solver.py solvers/baselines/mds_pgd.py solvers/baselines/levenberg_marquardt.py \
        --run long --output results/final/objective-vs-time

For every solver and instance it records a trace with experiments.pipelines.record_trace (one fresh process
each, skipped when the trace already exists), then scores every snapshot with the official
projection and objective. It writes:

    OUTPUT/traces/<solver>-<instance>-<run>.npz   recorded snapshots
    OUTPUT/objective-vs-time-<run>.csv           solver, instance, run, budget_s, iteration, elapsed_s, objective, stage
    OUTPUT/objective-vs-time-<run>.png / .pdf    one panel per instance, log objective against elapsed time

Traces run in-process and recording costs some time, so they show the shape of each curve.
Official objective, time and memory come from experiments.pipelines.benchmark (the course runner).
Use --plot-only to redraw from an existing CSV, and --record-only to record traces without scoring
them (parallel jobs that share one output folder record, and one final call scores).
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from experiments.pipelines.paths import COURSE, ROOT

COLUMNS = ("solver", "instance", "run", "budget_s", "iteration", "elapsed_s", "objective", "stage")
# Reference categorical palette, slots 1-3 in fixed order (dataviz skill); line styles are a second cue.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
STYLES = ("-", "--", ":", "-.", (0, (5, 1)), (0, (1, 1)))


def solver_name(path):
    """Readable label: the root solver.py is the submitted solver."""
    path = Path(path).resolve()
    return "final (solver.py)" if path == ROOT / "solver.py" else path.stem


def trace_path(out, solver, instance, run):
    stem = "final" if solver_name(solver).startswith("final") else Path(solver).stem
    return out / "traces" / f"{stem}-{Path(instance).stem}-{run}.npz"


def record(solver, instance, run, path):
    if path.exists():
        print(f"keep  {path}")
        return
    print(f"record {path}", flush=True)
    subprocess.run([sys.executable, "-B", "-m", "experiments.pipelines.record_trace", instance, str(solver),
                    "--run", run, "--record-only", "--output", str(path)], cwd=ROOT, check=True)


def score(solvers, instances, run, out):
    sys.path.insert(0, str(COURSE))
    import problem
    from experiments.pipelines.convergence_trace import Trace

    budget = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"][run]
    rows = []
    for instance in instances:
        param = problem.load(COURSE / "public" / instance)
        for solver in solvers:
            trace = Trace.load(trace_path(out, solver, instance, run))
            for x, it, t, stage in zip(trace.positions, trace.iterations, trace.elapsed_s, trace.stages):
                f = float(problem.objective(problem.project(x, param), param))
                rows.append(dict(solver=solver_name(solver), instance=instance, run=run, budget_s=budget,
                                 iteration=it, elapsed_s=t, objective=f, stage=stage))
    return rows


def write_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return [dict(r, elapsed_s=float(r["elapsed_s"]), objective=float(r["objective"]),
                     budget_s=float(r["budget_s"])) for r in csv.DictReader(fh)]


def plot(rows, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    instances = sorted({r["instance"] for r in rows})
    solvers = list(dict.fromkeys(r["solver"] for r in rows))  # first-seen order keeps colors fixed
    cols = 3
    nrows = -(-len(instances) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(4.2 * cols, 3.0 * nrows), squeeze=False)
    for ax, instance in zip(axes.flat, instances):
        for k, solver in enumerate(solvers):
            pts = sorted((r["elapsed_s"], r["objective"]) for r in rows
                         if r["instance"] == instance and r["solver"] == solver and r["objective"] > 0)
            if pts:
                t, f = zip(*pts)
                ax.step(t, f, where="post", color=COLORS[k % len(COLORS)], linestyle=STYLES[k % len(STYLES)],
                        linewidth=2, label=solver)
        ax.set_yscale("log")
        ax.set_title(instance.removesuffix(".npz"), fontsize=10, loc="left")
        ax.grid(True, which="major", color="#e4e4e4", linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8, colors="#555555")
    for ax in axes.flat[len(instances):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("elapsed time (s)", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("objective (log)", fontsize=9)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    budget = rows[0]["budget_s"]
    fig.suptitle(f"Objective against time, {budget:g} s budget (diagnostic traces)", fontsize=11)
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=len(solvers),
               frameon=False, fontsize=9)
    for suffix in ("png", "pdf"):
        fig.savefig(f"{stem}.{suffix}", dpi=200, bbox_inches="tight")
    print(f"wrote {stem}.png and .pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("solvers", nargs="*", type=Path, help="solver files that define solve(..., record=None)")
    parser.add_argument("--only", nargs="+", metavar="INSTANCE", help="public instance filenames (default: all)")
    parser.add_argument("--run", choices=("short", "long"), default="long")
    parser.add_argument("--output", type=Path, required=True, help="output folder")
    parser.add_argument("--plot-only", action="store_true", help="redraw from the existing CSV")
    parser.add_argument("--record-only", action="store_true",
                        help="record missing traces only; write no CSV or plot")
    args = parser.parse_args()

    out = args.output
    stem = out / f"objective-vs-time-{args.run}"
    csv_path = stem.with_suffix(".csv")
    if args.plot_only:
        plot(read_csv(csv_path), stem)
        return
    if not args.solvers:
        parser.error("give at least one solver file")
    instances = args.only or sorted(p.name for p in (COURSE / "public").glob("*.npz"))
    out.mkdir(parents=True, exist_ok=True)
    for instance in instances:
        for solver in args.solvers:
            record(solver, instance, args.run, trace_path(out, solver, instance, args.run))
    if args.record_only:
        return
    rows = score(args.solvers, instances, args.run, out)
    write_csv(rows, csv_path)
    print(f"wrote {csv_path} ({len(rows)} rows)")
    plot(rows, stem)


if __name__ == "__main__":
    main()
