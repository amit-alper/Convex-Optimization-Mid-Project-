"""07 Scaling (M1): does the reviewed solver stay safe and effective up to 5,000 nodes, as graded?

The reviewed solver (solvers/final/combined_solver.py) through the course runner (fresh
process, one CPU thread, exactly as graded) on every suite instance at 5 s and 20 s: 57 instances x 2
budgets, one run each, the budget order alternating by seed. Per run: status, solver seconds, peak
memory, objective, and the position error against x_true. Rows are saved after every run; a rerun
skips the runs already saved (--fresh starts over).

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/07-synthetic-data/run.py --only scaling   # about 30 minutes
    ... --only scaling --instances C-5000 H3      # a subset (name prefixes)
    python -B experiments/validation/07-synthetic-data/run.py --only scaling --plot-only
"""

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, COURSE, MAGENTA, ORANGE, SOLVERS, TEXT, TEXT_2, YELLOW, folder, read_csv, save, style,
    titled_figure, write_csv,
)

import numpy as np  # noqa: E402

import problem  # noqa: E402
from common.runner import run, value  # noqa: E402
from experiments.pipelines.synthetic import position_error  # noqa: E402

_spec = importlib.util.spec_from_file_location("suite", Path(__file__).with_name("suite.py"))
suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(suite)

SOLVER = SOLVERS / "final/combined_solver.py"
BUDGETS = (5.0, 20.0)
SAFE_SHARE = 0.9          # a run above 0.9 x budget leaves too little margin on a slower grader
FIELDS = ("name", "config", "family", "n", "seed", "budget", "status", "seconds", "share_of_budget",
          "peak_mem_mb", "objective", "objective_at_truth", "rmse_over_R", "nodes_off_by_R", "mirrored")
SUMMARY = ("config", "family", "n", "runs", "not_ok", "max_share_5s", "max_share_20s", "max_mem_mb",
           "median_gap_pct", "min_gap_pct", "max_gap_pct", "rmse_5s", "rmse_20s", "off_5s", "off_20s")
COLORS = {"B": BLUE, "C": ORANGE, "D": AQUA, "H0": YELLOW, "H1": MAGENTA, "H3": TEXT_2, "H5": TEXT, "A": "#8a8f98"}


def course_row(name, budget):
    path = suite.INSTANCES / f"{name}.npz"
    param = problem.load(path)
    result = run(str(SOLVER), "problem", str(path), budget, root=str(COURSE))
    objective = value(problem, param, result)
    config, family, n, seed = suite.config_of(name)
    row = {"name": name, "config": config, "family": family, "n": n, "seed": seed, "budget": budget,
           "status": result["status"], "seconds": result["time"],
           "share_of_budget": result["time"] / budget if result["time"] is not None else "",
           "peak_mem_mb": result["peak_mem_mb"], "objective": objective if objective is not None else "",
           "objective_at_truth": param.objective(param.x_true), "rmse_over_R": "", "nodes_off_by_R": "", "mirrored": ""}
    if objective is not None:
        rmse, off, mirrored = position_error(param, problem.project(result["x"], param),
                                             param.meta["synthetic"]["radius"])
        row.update(rmse_over_R=rmse, nodes_off_by_R=off, mirrored=int(mirrored))
    return row


def measure(tables, prefixes, fresh):
    path = tables / "scaling.csv"
    rows = [] if fresh or not path.exists() else read_csv(path)
    done = {(r["name"], float(r["budget"])) for r in rows}
    for name in suite.suite_names(prefixes):
        seed = suite.config_of(name)[3]
        for budget in (BUDGETS if seed % 2 == 0 else BUDGETS[::-1]):
            if (name, budget) in done:
                continue
            row = course_row(name, budget)
            rows.append(row)
            write_csv(path, rows, FIELDS)
            print(f"  {name:<12} {budget:>4g} s  {row['status']:<7} {row['seconds'] or 0:6.2f} s  "
                  f"{row['peak_mem_mb']:6.0f} MB  {row['objective'] or float('nan'):.4e}  "
                  f"rmse {row['rmse_over_R'] or float('nan'):.2f} R", flush=True)


def as_float(value):
    return float(value) if value not in ("", None) else np.nan


def summarize(rows):
    """Per config: statuses, worst share of the budget, memory, the 5 s -> 20 s gap over seeds, position errors."""
    out = []
    for config in sorted({r["config"] for r in rows}, key=suite.sort_key):
        mine = [r for r in rows if r["config"] == config]
        by = {(r["seed"], float(r["budget"])): r for r in mine}
        gaps = []
        for seed in sorted({r["seed"] for r in mine}):
            short, long_ = by.get((seed, 5.0)), by.get((seed, 20.0))
            if short and long_ and short["objective"] and long_["objective"]:
                o5, o20 = float(short["objective"]), float(long_["objective"])
                gaps.append(100 * (o5 - o20) / o5)

        def stat(key, budget, fn=np.nanmedian):
            values = [as_float(r[key]) for r in mine if float(r["budget"]) == budget]
            return float(fn(values)) if values and not all(np.isnan(values)) else np.nan

        out.append({"config": config, "family": mine[0]["family"], "n": int(mine[0]["n"]), "runs": len(mine),
                    "not_ok": sum(r["status"] != "ok" for r in mine),
                    "max_share_5s": stat("share_of_budget", 5.0, np.nanmax),
                    "max_share_20s": stat("share_of_budget", 20.0, np.nanmax),
                    "max_mem_mb": max(as_float(r["peak_mem_mb"]) for r in mine),
                    "median_gap_pct": float(np.median(gaps)) if gaps else np.nan,
                    "min_gap_pct": min(gaps) if gaps else np.nan, "max_gap_pct": max(gaps) if gaps else np.nan,
                    "rmse_5s": stat("rmse_over_R", 5.0), "rmse_20s": stat("rmse_over_R", 20.0),
                    "off_5s": stat("nodes_off_by_R", 5.0), "off_20s": stat("nodes_off_by_R", 20.0)})
    return out


def markdown(summary):
    lines = ["| config | runs | not ok | max time / budget, 5 s | 20 s | peak MB | 5 s -> 20 s gap, median (range) "
             "| RMS error / R, 5 s | 20 s | nodes off by > R, 5 s | 20 s |",
             "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    for s in summary:
        lines.append(f"| {s['config']} | {s['runs']} | {s['not_ok']} | {s['max_share_5s']:.2f} | "
                     f"{s['max_share_20s']:.2f} | {s['max_mem_mb']:.0f} | {s['median_gap_pct']:+.2f}% "
                     f"({s['min_gap_pct']:+.2f} to {s['max_gap_pct']:+.2f}) | {s['rmse_5s']:.2f} | "
                     f"{s['rmse_20s']:.2f} | {s['off_5s']:.2f} | {s['off_20s']:.2f} |")
    lines.append("")
    lines.append("Gap: % lower objective at 20 s than at 5 s on the same instance, median over seeds. "
                 "Errors: medians over seeds.")
    return "\n".join(lines) + "\n"


def plot(summary, figures):
    fig, axes = titled_figure(
        "07  Scaling: the reviewed solver from 1,500 to 5,000 nodes, as graded",
        "Process: course runner (fresh process, one CPU thread), 5 s and 20 s, 3 seeds per point. Left: median gap "
        "(lower objective at 20 s than at 5 s). Middle: slowest return as a share of the budget. Right: peak memory.",
        ncols=3, size=(15, 4.8))
    gap_ax, time_ax, mem_ax = axes[0]
    for family in suite.FAMILY_ORDER:
        mine = sorted((s for s in summary if s["family"] == family), key=lambda s: s["n"])
        if not mine:
            continue
        n = [s["n"] for s in mine]
        style_kw = dict(color=COLORS[family], marker="o", markersize=4, label=family)
        if family != "A":
            gap_ax.plot(n, [s["median_gap_pct"] for s in mine], **style_kw)
        time_ax.plot(n, [s["max_share_5s"] for s in mine], linestyle="-", **style_kw)
        time_ax.plot(n, [s["max_share_20s"] for s in mine], linestyle=":", color=COLORS[family], marker="s",
                     markersize=3)
        mem_ax.plot(n, [s["max_mem_mb"] for s in mine], **style_kw)
    gap_ax.axhline(0.5, color=TEXT, linestyle="--", linewidth=1)
    gap_ax.annotate("0.5%: speed work threshold (exp 06)", (gap_ax.get_xlim()[0], 0.5), xytext=(4, 4),
                    textcoords="offset points", fontsize=8, color=TEXT)
    time_ax.axhline(SAFE_SHARE, color=TEXT, linestyle="--", linewidth=1)
    for ax, label in ((gap_ax, "5 s -> 20 s gap, %"), (time_ax, "max time / budget (solid 5 s, dotted 20 s)"),
                      (mem_ax, "peak memory, MB")):
        ax.set_xlabel("nodes n")
        ax.set_ylabel(label)
        style(ax)
    gap_ax.legend(frameon=False, fontsize=8, ncols=4)
    save(fig, figures / "scaling.png", top=0.8)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--instances", nargs="+", help="only suite names starting with these prefixes")
    parser.add_argument("--fresh", action="store_true", help="discard saved runs and start over")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        measure(tables, args.instances, args.fresh)
    summary = summarize(read_csv(tables / "scaling.csv"))
    write_csv(tables / "scaling-summary.csv", summary, SUMMARY)
    text = markdown(summary)
    (tables / "scaling.md").write_text(text, encoding="utf-8")
    print(text)
    plot(summary, figures)


if __name__ == "__main__":
    main()
