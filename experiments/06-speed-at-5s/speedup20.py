"""06 part speedup20: the reviewed 20 s solver as if the machine were N times faster (or slower, N < 1).

Same emulation as part speedup, for the 20 s recipe (solvers/gnc_v5_lbfgsb_combined_lifting.py, which
runs gnc_v5_lbfgsb_repeated_lifting at 20 s). Every time setting is multiplied by N: the budget (20 s),
the cap of each lift (10 s), the time a lift needs to start (2 s), and the curvature cap (2 s).
N = 1 is the reviewed 20 s solver exactly.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/06-speed-at-5s/run.py --only speedup20
    options: --instances B_1 C_1 ...  --factors 0.5 0.75 1 1.5 2  --repeats 3
"""

import argparse
import sys
from functools import partial
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, ORANGE, TEXT, TEXT_2, folder, load, read_csv, save, style, titled_figure, write_csv,
)

import numpy as np  # noqa: E402

import gnc_v5_lbfgsb_combined_lifting as combined  # noqa: E402
import gnc_v5_lbfgsb_lifting as integrated  # noqa: E402
import problem  # noqa: E402
from gnc_v5_lbfgsb import run as run_lbfgsb  # noqa: E402
from optimizers.dimension_lifting import CURVATURE_CAP_S, prepare_lift  # noqa: E402

FIELDS = ("instance", "factor", "repeat", "budget_s", "objective", "seconds", "lift")
INSTANCES = ("B_1", "B_2", "B_3", "C_1", "C_2", "C_3", "D_1", "D_2", "D_3")
FACTORS = (0.5, 0.75, 1.0, 1.5, 2.0)
BUDGET_S = integrated.LONG_BUDGET_S
COLORS = {"B": BLUE, "C": ORANGE, "D": AQUA}


def lift_statuses(report):
    second = report.get("second_attempt") or {}
    return "/".join(s for s in (report.get("status", ""), second.get("status", "")) if s)


def run_scaled(param, factor):
    """The reviewed 20 s solver with every time setting times `factor`: (x, lift report)."""
    if factor == 1.0:                                         # the reviewed solver itself
        x, budget = combined.run(param, BUDGET_S)
        return x, budget.lifting_report
    cap, need = integrated.LIFT_CAP_S * factor, integrated.MIN_REMAINING_S * factor
    prepare = partial(prepare_lift, curvature_cap_s=CURVATURE_CAP_S * factor)
    lift = partial(integrated.finish_lifting, prepare=prepare, cap_s=cap, min_remaining_s=need)
    report = {"status": "no-incumbent"}

    def finish(model, budget):                     # gnc_v5_lbfgsb_repeated_lifting with scaled times
        lift(model, budget, report)
        second = report["second_attempt"] = {}
        if report.get("status") != "improved":
            second["status"] = "first-lift-not-improved"
        elif budget.remaining() < need:
            second["status"] = "insufficient-time"
        else:
            lift(model, budget, second, attempt=2)

    x, _budget = run_lbfgsb(param, BUDGET_S * factor, finish=finish)
    return x, report


def measure(tables, instances, factors, repeats):
    path = tables / "speedup20.csv"
    redo = {(name, float(f)) for name in instances for f in factors}
    rows = [r for r in read_csv(path) if (r["instance"], float(r["factor"])) not in redo] if path.exists() else []
    for name in instances:
        param = load(name)
        for repeat in range(repeats):
            order = factors if repeat % 2 == 0 else factors[::-1]      # alternate order against drift
            for factor in order:
                started = perf_counter()
                x, report = run_scaled(param, factor)
                seconds = perf_counter() - started
                value = problem.objective(problem.project(x, param), param)
                rows.append({"instance": name, "factor": factor, "repeat": repeat, "budget_s": BUDGET_S * factor,
                             "objective": value, "seconds": round(seconds, 3), "lift": lift_statuses(report)})
                print(f"{name} x{factor:<5g} rep {repeat}  {value:.6e}  {seconds:5.2f}s  {lift_statuses(report)}",
                      flush=True)
        write_csv(path, rows, FIELDS)                           # saved per instance: a stop keeps the rest


def summarize(tables, rows):
    """Per instance and factor: median gain over the reviewed 20 s (N = 1)."""
    shown = sorted({float(r["factor"]) for r in rows} - {1.0})
    out = []
    lines = ["| Instance | " + " | ".join(f"×{f:g}" for f in shown) + " |", "|---|" + "---|" * len(shown)]
    for name in dict.fromkeys(r["instance"] for r in rows):
        mine = [r for r in rows if r["instance"] == name]
        median = {f: float(np.median([float(r["objective"]) for r in mine if float(r["factor"]) == f]))
                  for f in sorted({float(r["factor"]) for r in mine})}
        base = median[1.0]
        for f, value in median.items():
            out.append({"instance": name, "factor": f, "median_objective": value,
                        "gain_pct": round(100 * (base - value) / base, 3)})
        lines.append(f"| {name} | " + " | ".join(f"{100 * (base - median[f]) / base:+.2f}%" for f in shown) + " |")
    write_csv(tables / "speedup20-summary.csv", out, ("instance", "factor", "median_objective", "gain_pct"))
    lines += ["", "Cells: median gain over the reviewed 20 s solver (N = 1); N < 1 emulates a slower machine."]
    (tables / "speedup20.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return out


def plot(tables, figures):
    summary = summarize(tables, read_csv(tables / "speedup20.csv"))
    fig, axes = titled_figure(
        "06  Speed at 20 s: what does an N× faster (or slower) machine do to the 20 s result?",
        "Process: reviewed 20 s solver with every time setting × N (in-process, one thread), median of repeats. "
        "Gain = % lower than the reviewed 20 s (N = 1). Above 0 is better.",
        size=(10, 4.8))
    ax = axes[0][0]
    styles = {"_1": "-", "_2": "--", "_3": ":"}
    for name in dict.fromkeys(r["instance"] for r in summary):
        mine = [r for r in summary if r["instance"] == name]
        ax.plot([r["factor"] for r in mine], [r["gain_pct"] for r in mine], color=COLORS.get(name[0], TEXT),
                linestyle=styles.get(name[1:], "-"), marker="o", markersize=4, label=name)
    ticks = sorted({r["factor"] for r in summary})
    ax.axhline(0, color=TEXT, linewidth=1)
    ax.axvline(1.0, color=TEXT_2, linewidth=0.8, linestyle=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, [f"×{f:g}" for f in ticks])
    ax.set_xlabel("emulated speed N (below 1: a slower machine)", color=TEXT_2)
    ax.set_ylabel("gain over reviewed 20 s (%)")
    style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, ncols=3, loc="lower right")
    save(fig, figures / "speedup20.png", top=0.84)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instances", nargs="+", default=list(INSTANCES))
    parser.add_argument("--factors", nargs="+", type=float, default=list(FACTORS))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        measure(tables, args.instances, args.factors, args.repeats)
    plot(tables, figures)


if __name__ == "__main__":
    main()
