"""06 part speedup: the reviewed 5 s solver as if the machine were N times faster.

A speed-up of N lets every stage do N times the work in the same wall time. We emulate it by running
the reviewed 5 s recipe (solvers/final/short_lifting.py) with every time setting multiplied
by N: the budget (5 s), the lift escape (1.5 s) and its curvature cap (0.1 s). Stage shares are
fractions of the budget, so they scale with it. N = 1 is the reviewed 5 s solver exactly.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/speed/06-speed-at-5s/run.py
    options: --instances B_1 C_1 ...  --factors 1 1.25 1.5 2 4  --repeats 5
"""

import argparse
import sys
from functools import partial
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, ORANGE, TEXT, TEXT_2, YELLOW, ROOT, folder, load, read_csv, save, style,
    titled_figure, write_csv,
)

import numpy as np  # noqa: E402

import final.short_lifting as short  # noqa: E402
import problem  # noqa: E402
from final.lbfgsb_polish import run as run_lbfgsb  # noqa: E402
from final.lifting import finish_lifting  # noqa: E402
from optimizers.dimension_lifting import prepare_lift  # noqa: E402
from optimizers.height_recovery import FINAL_RESERVE_S  # noqa: E402

FIELDS = ("instance", "factor", "repeat", "budget_s", "objective", "seconds", "lift")
INSTANCES = ("B_1", "B_2", "B_3", "C_1", "C_2", "C_3", "D_1", "D_2", "D_3")
FACTORS = (1.0, 1.25, 1.5, 2.0, 4.0)
COLORS = {"B": BLUE, "C": ORANGE, "D": AQUA}
HEADROOM = ROOT / "results" / "validation" / "05-headroom" / "tables" / "breadth.csv"
MIN_GAP_PCT = 0.1     # below this the 5 s -> 20 s gap is noise, and a share of it closed means nothing


def run_scaled(param, factor):
    """The reviewed 5 s solver with every time setting times `factor`: (x, budget, lift report)."""
    if factor == 1.0:                                         # the reviewed solver itself
        x, budget = short.run(param, short.OFFICIAL_BUDGET_S)
        return x, budget, budget.lifting_report
    report = {"status": "no-incumbent"}
    prepare = partial(prepare_lift, curvature_cap_s=short.CURVATURE_CAP_S * factor, lift_share=short.LIFT_SHARE)

    def finish(model, budget):
        finish_lifting(model, budget, report, polish=short.polish_planar, prepare=prepare,
                       cap_s=short.ESCAPE_BUDGET_S * factor, min_remaining_s=FINAL_RESERVE_S)

    x, budget = run_lbfgsb(param, short.OFFICIAL_BUDGET_S * factor, finish=finish, polish=short.polish_planar,
                           reserve_s=short.ESCAPE_BUDGET_S * factor)
    return x, budget, report


def measure(tables, instances, factors, repeats):
    path = tables / "speedup.csv"
    redo = {(name, float(f)) for name in instances for f in factors}     # keep rows of other factors
    rows = [r for r in read_csv(path) if (r["instance"], float(r["factor"])) not in redo] if path.exists() else []
    for name in instances:
        param = load(name)
        for repeat in range(repeats):
            order = factors if repeat % 2 == 0 else factors[::-1]      # alternate order against drift
            for factor in order:
                started = perf_counter()
                x, _budget, report = run_scaled(param, factor)
                seconds = perf_counter() - started
                value = problem.objective(problem.project(x, param), param)
                rows.append({"instance": name, "factor": factor, "repeat": repeat,
                             "budget_s": short.OFFICIAL_BUDGET_S * factor, "objective": value,
                             "seconds": round(seconds, 3), "lift": report.get("status", "")})
                print(f"{name} x{factor:<5g} rep {repeat}  {value:.6e}  {seconds:5.2f}s  {report.get('status', '')}",
                      flush=True)
        write_csv(path, rows, FIELDS)                           # saved per instance: a stop keeps the rest


def reference_20s(name):
    """Median objective of the reviewed 20 s solver over its 5 seeds (experiment 05), or None."""
    if not HEADROOM.exists():
        return None
    values = [float(r["objective"]) for r in read_csv(HEADROOM)
              if r["instance"] == name and r["variant"] == "reviewed"]
    return float(np.median(values)) if values else None


def summarize(tables, rows):
    """Per instance and factor: median gain over the reviewed 5 s, and share of the 5 s -> 20 s gap closed."""
    shown = sorted({float(r["factor"]) for r in rows} - {1.0})
    out, lines = [], ["| Instance | 5 s → 20 s gap | " + " | ".join(f"×{f:g}" for f in shown) + " |",
                      "|---|---|" + "---|" * len(shown)]
    for name in dict.fromkeys(r["instance"] for r in rows):
        mine = [r for r in rows if r["instance"] == name]
        factors = sorted({float(r["factor"]) for r in mine})
        median = {f: float(np.median([float(r["objective"]) for r in mine if float(r["factor"]) == f]))
                  for f in factors}
        base, long_ = median[1.0], reference_20s(name)
        gap = 100 * (base - long_) / base if long_ else np.nan
        cells = []
        for f in factors:
            gain = 100 * (base - median[f]) / base
            closed = 100 * (base - median[f]) / (base - long_) if long_ and gap >= MIN_GAP_PCT else np.nan
            out.append({"instance": name, "factor": f, "median_objective": median[f], "gain_pct": round(gain, 3),
                        "gap_closed_pct": round(closed, 1), "gap_5s_to_20s_pct": round(gap, 3)})
            if f != 1.0:
                cells.append(f"{gain:+.2f}%" + ("" if np.isnan(closed) else f" ({closed:.0f}%)"))
        lines.append(f"| {name} | {gap:.2f}% | " + " | ".join(cells) + " |")
    write_csv(tables / "speedup-summary.csv", out,
              ("instance", "factor", "median_objective", "gain_pct", "gap_closed_pct", "gap_5s_to_20s_pct"))
    lines.append("")
    lines.append("Cells: median gain over the reviewed 5 s solver (share of the 5 s → 20 s gap closed; "
                 f"left out where the gap is below {MIN_GAP_PCT:g}%).")
    (tables / "speedup.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return out


def plot(tables, figures):
    rows = read_csv(tables / "speedup.csv")
    summary = summarize(tables, rows)
    fig, axes = titled_figure(
        "06  Speed at 5 s: how much would an N× faster solver gain on the 5 s budget?",
        "Process: reviewed 5 s solver with every time setting × N (in-process, one thread), median of 5 repeats. "
        "Gain = % lower than the reviewed 5 s (N = 1). Above 0 is better.",
        size=(10, 4.8))
    ax = axes[0][0]
    styles = {"_1": "-", "_2": "--", "_3": ":"}
    for name in dict.fromkeys(r["instance"] for r in summary):
        mine = [r for r in summary if r["instance"] == name]
        ax.plot([r["factor"] for r in mine], [r["gain_pct"] for r in mine], color=COLORS.get(name[0], TEXT),
                linestyle=styles.get(name[1:], "-"), marker="o", markersize=4, label=name)
    ax.axhline(0, color=TEXT, linewidth=1)
    ax.axvline(1.0, color=TEXT_2, linewidth=0.8, linestyle=":")     # left of it: a slower machine
    ax.axvspan(1.12, 1.28, color=YELLOW, alpha=0.25, zorder=0)
    ax.set_xscale("log", base=2)
    ticks = sorted({r["factor"] for r in summary})
    ax.set_xticks(ticks, [f"×{f:g}" for f in ticks])
    ax.set_xlabel("emulated speed N (below 1: a slower machine; shaded: Liam's sparse-reuse estimate 1.12–1.28×)",
                  color=TEXT_2)
    ax.set_ylabel("gain over reviewed 5 s (%)")
    style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, ncols=3, loc="upper left")
    save(fig, figures / "speedup.png", top=0.84)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instances", nargs="+", default=list(INSTANCES))
    parser.add_argument("--factors", nargs="+", type=float, default=list(FACTORS))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        measure(tables, args.instances, args.factors, args.repeats)
    plot(tables, figures)


if __name__ == "__main__":
    main()
