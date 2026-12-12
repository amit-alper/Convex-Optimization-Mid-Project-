"""Wall time and solving memory per instance type: the submitted solver against the two baselines.

Reads the CSVs written by run_cluster.sh (experiments.pipelines.benchmark format) and writes

    evaluation/results/tables/summary.csv        time and memory per type, budget and solver (median, min, max)
    evaluation/results/tables/per-instance.csv   objective, time and memory per instance, budget and solver,
                                                 with the objective relative to the better baseline
    evaluation/results/figures/time-memory.png   (and .pdf) one column per instance type A-D

    python -B evaluation/plot.py                    # every resources CSV in evaluation/results/tables
    python -B evaluation/plot.py path/to/run.csv    # only these CSVs
    python -B evaluation/plot.py docs/benchmarks/final-4944b15/official.csv --out evaluation/results/archive-4944b15
                                                    # the archived final benchmark (no import-only controls:
                                                    # the memory row then shows raw peak memory)

What is measured
- Wall time: the course runner imports the solver file (NumPy, SciPy, our code) before it starts the
  clock and times only solver(param, max_time), so imports are already excluded.
- Memory: the runner reports the process's peak resident memory, which includes Python, NumPy, SciPy,
  our modules and the loaded instance. Each solver has an import-only control (import_only/) that
  loads the same modules and instance and returns x0 at once. Solving memory = solver peak minus the
  median peak of its control on the same instance and budget. Both raw numbers are kept in the CSVs.

Each dot is one solver call (instance x repeat); the bar marks the median. Dotted lines mark the
5 s and 20 s limits.
"""

import argparse
import csv
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluation" / "results"
TABLES, FIGURES = OUT / "tables", OUT / "figures"

# Solver label, color and marker in fixed order (reference categorical palette, slots 1-3).
SOLVERS = {
    "final": ("Our solver", "#257de0", "o"),
    "mds_pgd": ("Baseline 1: MDS-MAP + PGD", "#f47230", "s"),
    "levenberg_marquardt": ("Baseline 2: LM from x0", "#00b894", "^"),
}
FAMILIES = ("A", "B", "C", "D")
RUNS = (("short", "5 s"), ("long", "20 s"))
MEMORY = ("peak_memory_mb", "import_memory_mb", "solve_memory_mb")
PLOTTED = (("runtime_s", "wall time (s)"), ("solve_memory_mb", "memory used by solving (MB)"))


# Earlier file names of the submitted solver, as recorded in archived benchmark CSVs.
FINAL_NAMES = {"gnc_v5_lbfgsb_combined_lifting", "combined_solver"}


def solver_key(path):
    """Root solver.py -> 'final'; import_only/<name>_imports.py -> '<name>_imports'; else the file stem."""
    path = path.replace("\\", "/")
    name = Path(path).name
    if name == "solver.py" and not path.endswith("solvers/solver.py"):
        return "final"
    return "final" if Path(path).stem in FINAL_NAMES else Path(path).stem


def read_rows(files):
    rows, failed = [], 0
    for f in files:
        with open(f, newline="", encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                if r["status"] != "ok":
                    failed += 1
                    print(f"not ok: {Path(f).name} {r['solver']} {r['instance']} {r['run']}: {r['status']}")
                    continue
                rows.append(dict(solver=solver_key(r["solver"]), family=r["instance"][0], run=r["run"],
                                 instance=r["instance"].removesuffix(".npz"), objective=float(r["objective"]),
                                 runtime_s=float(r["runtime_s"]), peak_memory_mb=float(r["peak_memory_mb"])))
    print(f"{len(rows)} ok calls from {len(files)} file(s); {failed} not ok")
    return rows


def add_solve_memory(rows):
    """Subtract the median peak of each solver's import-only control on the same instance and budget."""
    floors = {}
    for r in rows:
        if r["solver"].endswith("_imports"):
            floors.setdefault((r["solver"].removesuffix("_imports"), r["instance"], r["run"]), []).append(
                r["peak_memory_mb"])
    missing = set()
    for r in rows:
        if r["solver"] not in SOLVERS:
            continue
        floor = floors.get((r["solver"], r["instance"], r["run"]))
        if floor is None:
            missing.add(r["solver"])
            continue
        r["import_memory_mb"] = statistics.median(floor)
        r["solve_memory_mb"] = max(r["peak_memory_mb"] - r["import_memory_mb"], 0.0)
    if missing:
        print(f"no import-only control for {sorted(missing)}: solving memory left blank for them")
    return [r for r in rows if r["solver"] in SOLVERS]


def values(rows, solver, metric, **where):
    return [r[metric] for r in rows if r["solver"] == solver and metric in r
            and all(r[k] == v for k, v in where.items())]


def write_summary(rows, path):
    metrics = ("runtime_s", *MEMORY)
    fields = ["family", "run", "solver", "calls"] + [f"{m}_{s}" for m in metrics for s in ("median", "min", "max")]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for family in FAMILIES:
            for run, _ in RUNS:
                for solver in SOLVERS:
                    calls = values(rows, solver, "runtime_s", family=family, run=run)
                    if not calls:
                        continue
                    row = dict(family=family, run=run, solver=solver, calls=len(calls))
                    for m in metrics:
                        v = values(rows, solver, m, family=family, run=run)
                        if v:
                            row.update({f"{m}_median": statistics.median(v), f"{m}_min": min(v), f"{m}_max": max(v)})
                    writer.writerow(row)
    print(f"wrote {path}")


def write_per_instance(rows, path):
    """Median over repeats per instance, budget and solver; ratio < 1 means lower than the better baseline."""
    def median(solver, metric, instance, run):
        v = values(rows, solver, metric, instance=instance, run=run)
        return statistics.median(v) if v else None

    fields = ["instance", "family", "run", "solver", "calls", "objective", "objective_vs_best_baseline",
              "runtime_s", *MEMORY]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for instance in sorted({r["instance"] for r in rows}):
            for run, _ in RUNS:
                baselines = [median(b, "objective", instance, run) for b in ("mds_pgd", "levenberg_marquardt")]
                best = min((b for b in baselines if b is not None), default=None)
                for solver in SOLVERS:
                    calls = values(rows, solver, "objective", instance=instance, run=run)
                    if not calls:
                        continue
                    objective = statistics.median(calls)
                    row = dict(instance=instance, family=instance[0], run=run, solver=solver, calls=len(calls),
                               objective=objective, objective_vs_best_baseline=objective / best if best else None,
                               runtime_s=median(solver, "runtime_s", instance, run))
                    row.update({m: median(solver, m, instance, run) for m in MEMORY})
                    writer.writerow(row)
    print(f"wrote {path}")


def plot(rows, stem):
    corrected = any("solve_memory_mb" in r for r in rows)
    plotted = PLOTTED if corrected else (
        PLOTTED[0], ("peak_memory_mb", "peak memory (MB, incl. Python, NumPy, SciPy)"))
    fig, axes = plt.subplots(len(plotted), len(FAMILIES), figsize=(13, 6.4), sharey="row", squeeze=False)
    width = 0.8 / len(SOLVERS)
    for col, family in enumerate(FAMILIES):
        for row, (metric, label) in enumerate(plotted):
            ax = axes[row, col]
            for x, (run, _) in enumerate(RUNS):
                for k, (solver, (name, color, marker)) in enumerate(SOLVERS.items()):
                    v = values(rows, solver, metric, family=family, run=run)
                    if not v:
                        continue
                    centre = x + (k - (len(SOLVERS) - 1) / 2) * width
                    spread = [centre + width * 0.3 * ((i % 5) / 4 - 0.5) for i in range(len(v))]
                    ax.scatter(spread, v, s=16, color=color, marker=marker, alpha=0.55, linewidths=0,
                               label=name if (row, col, x) == (0, 0, 0) else None)
                    ax.hlines(statistics.median(v), centre - width * 0.4, centre + width * 0.4,
                              color=color, linewidth=2.5)
                if metric == "runtime_s":
                    limit = 5 if run == "short" else 20
                    ax.hlines(limit, x - 0.45, x + 0.45, color="#9c9c9c", linestyle=":", linewidth=1.2)
            ax.set_xticks(range(len(RUNS)), [r[1] for r in RUNS])
            ax.set_xlim(-0.5, len(RUNS) - 0.5)
            ax.grid(True, axis="y", color="#e4e4e4", linewidth=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=8, colors="#555555")
            if col == 0:
                ax.set_ylabel(label, fontsize=9)
            if row == 0:
                ax.set_title(f"type {family}", fontsize=10, loc="left")
    for ax in axes[:, 0]:  # after all panels are drawn, so the shared limits cover every type
        ax.set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Wall time and memory used by solving, per instance type "
                 "(course runner, one CPU thread; library imports excluded)" if corrected else
                 "Wall time and peak memory per instance type (course runner, one CPU thread)", fontsize=11)
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=len(labels),
               frameon=False, fontsize=9)
    for suffix in ("png", "pdf"):
        fig.savefig(f"{stem}.{suffix}", dpi=200, bbox_inches="tight")
    print(f"wrote {stem}.png and .pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csvs", nargs="*", type=Path, help="benchmark CSVs (default: resources-*.csv in the tables folder)")
    parser.add_argument("--out", type=Path, default=OUT, help="output folder for tables/ and figures/")
    args = parser.parse_args()
    files = args.csvs or sorted(TABLES.glob("resources-*.csv"))
    if not files:
        sys.exit(f"no CSVs given and none in {TABLES}; run evaluation/run_cluster.sh first")
    rows = add_solve_memory(read_rows(files))
    tables, figures = args.out / "tables", args.out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    write_summary(rows, tables / "summary.csv")
    write_per_instance(rows, tables / "per-instance.csv")
    plot(rows, figures / "time-memory")


if __name__ == "__main__":
    main()
