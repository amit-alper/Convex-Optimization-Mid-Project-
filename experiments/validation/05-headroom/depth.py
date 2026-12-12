"""05 part depth: one long run that keeps lifting until the lifts stop paying, alone and after breadth.

Two arms per instance, each with --budget seconds (default 300 s; the solver returns by 0.85 of it):

    depth             the reviewed pipeline (start, warm-up, GNC, LM, L-BFGS-B), then lifts until
                      3 in a row fail to improve (headroom_arms.lift_until_stall)
    breadth+depth     the same lifts, starting from the best point of the breadth part
                      (needs results/validation/05-headroom/tables/breadth-best-<instance>.npy)

The figure puts all three arms on one time axis: breadth is drawn as the best over its 20 s calls
in the order they ran (an ensemble run one after another), and breadth+depth starts where breadth ends.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/05-headroom/run.py --only depth
    options: --instances B_1 C_1 D_1  --budget 300
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import headroom_arms as arms  # noqa: E402
from experiments.common import (  # noqa: E402
    AQUA, BLUE, ORANGE, TEXT, TEXT_2, folder, load, read_csv, save, style, titled_figure, write_csv,
)

import numpy as np  # noqa: E402

import problem  # noqa: E402

ARMS = ("depth", "breadth+depth")
SUMMARY_FIELDS = ("instance", "arm", "budget_s", "start_objective", "objective", "seconds", "lifts",
                  "improving_lifts", "status")
CURVE_FIELDS = ("instance", "arm", "seconds", "best")
ATTEMPT_FIELDS = ("instance", "arm", "attempt", "cap_s", "status", "improved", "best", "elapsed_s")
DEFAULT_INSTANCES = ("B_1", "C_1", "D_1")


def run_arm(param, arm, budget, tables, name):
    """(x, start objective, budget, report) of one arm, or None when its start is missing."""
    if arm == "depth":
        x, run_budget, report = arms.run_depth(param, budget)
        return x, np.nan, run_budget, report
    start_path = tables / f"breadth-best-{name}.npy"
    if not start_path.exists():
        print(f"{name} {arm}: no {start_path.name}; run the breadth part first", flush=True)
        return None
    start = np.load(start_path)
    start_f = problem.objective(problem.project(start, param), param)
    x, run_budget, report = arms.run_depth_from(param, start, budget)
    return x, start_f, run_budget, report


def measure(tables, instances, budget):
    paths = {key: tables / f"depth-{key}.csv" for key in ("summary", "curves", "attempts")}
    kept = {key: [r for r in read_csv(path) if r["instance"] not in instances] if path.exists() else []
            for key, path in paths.items()}
    for name in instances:
        param = load(name)
        for arm in ARMS:
            result = run_arm(param, arm, budget, tables, name)
            if result is None:
                continue
            x, start_f, run_budget, report = result
            value = problem.objective(problem.project(x, param), param)
            attempts = report.get("attempts", [])
            kept["summary"].append({
                "instance": name, "arm": arm, "budget_s": budget, "start_objective": start_f,
                "objective": value, "seconds": round(run_budget.elapsed(), 3), "lifts": len(attempts),
                "improving_lifts": sum(a["improved"] for a in attempts), "status": report.get("status", "")})
            curve = arms.best_so_far(run_budget.log)
            if np.isfinite(start_f):                   # the inherited start is not in the budget log
                curve = [(0.0, start_f)] + [(s, f) for s, f in curve if f < start_f]
            kept["curves"] += [{"instance": name, "arm": arm, "seconds": round(s, 3), "best": f}
                               for s, f in curve]
            kept["attempts"] += [{"instance": name, "arm": arm, **a} for a in attempts]
            print(f"{name} {arm:14s} {value:.6e}  {run_budget.elapsed():6.1f}s  "
                  f"{len(attempts)} lifts, {report.get('status', '')}", flush=True)
            for key, fields in (("summary", SUMMARY_FIELDS), ("curves", CURVE_FIELDS),
                                ("attempts", ATTEMPT_FIELDS)):
                write_csv(paths[key], kept[key], fields)     # saved per arm: a stop keeps the rest


def breadth_curve(rows):
    """[(seconds, best)] for breadth calls run one after another in their recorded order."""
    curve, total, best = [], 0.0, np.inf
    for row in rows:
        total += float(row["seconds"])
        best = min(best, float(row["objective"]))
        curve.append((total, best))
    return curve


def reviewed_reference(breadth_rows, depth_summary, name):
    """The reviewed solver's 20 s objective: breadth's (reviewed, seed 0) row when present."""
    for row in breadth_rows:
        if row["instance"] == name and row["variant"] == "reviewed" and row["seed"] == "0":
            return float(row["objective"])
    return None


def summarize(tables, breadth_rows, summary):
    """Markdown table: reviewed 20 s, best of each arm, and the headroom against the reviewed result."""
    lines = ["| Instance | Reviewed 20 s | Best breadth (20 s calls) | Depth | Breadth+depth | Headroom |",
             "|---|---|---|---|---|---|"]
    rows_out = []
    for name in dict.fromkeys(r["instance"] for r in summary):
        reference = reviewed_reference(breadth_rows, summary, name)
        mine = [float(r["objective"]) for r in breadth_rows if r["instance"] == name]
        breadth_best = min(mine) if mine else np.nan
        arm_values = {r["arm"]: float(r["objective"]) for r in summary if r["instance"] == name}
        best = np.nanmin([breadth_best, *arm_values.values()])
        headroom = 100 * (reference - best) / reference if reference else np.nan
        cells = [reference or np.nan, breadth_best, arm_values.get("depth", np.nan),
                 arm_values.get("breadth+depth", np.nan)]
        lines.append(f"| {name} | " + " | ".join("—" if np.isnan(v) else f"{v:.4e}" for v in cells)
                     + f" | {headroom:.2f}% |")
        rows_out.append({"instance": name, "reviewed_20s": cells[0], "best_breadth": cells[1],
                         "depth": cells[2], "breadth_depth": cells[3], "headroom_pct": round(headroom, 3)})
    (tables / "headroom.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(tables / "headroom.csv", rows_out,
              ("instance", "reviewed_20s", "best_breadth", "depth", "breadth_depth", "headroom_pct"))
    print("\n".join(lines))


def plot(tables, figures):
    summary = read_csv(tables / "depth-summary.csv")
    curves = read_csv(tables / "depth-curves.csv")
    breadth_rows = read_csv(tables / "breadth.csv") if (tables / "breadth.csv").exists() else []
    summarize(tables, breadth_rows, summary)
    instances = list(dict.fromkeys(r["instance"] for r in summary))
    fig, axes = titled_figure(
        "05  Headroom: what more time buys, by depth (more lifts) and by breadth (more starts)",
        "Process: best objective found against total compute seconds (in-process, one thread). "
        "Depth: one long run lifting until 3 lifts fail. Breadth: 20 s calls of every variant and seed, "
        "one after another. Gain = % lower than the reviewed 20 s result; above 0 is better.",
        ncols=len(instances), size=(max(10.0, 4.8 * len(instances)), 4.8))
    for ax, name in zip(axes[0], instances):
        reference = reviewed_reference(breadth_rows, summary, name)
        if reference is None:            # without breadth, compare against the depth run's own 17 s point
            depth = [(float(r["seconds"]), float(r["best"])) for r in curves
                     if r["instance"] == name and r["arm"] == "depth"]
            reference = min(f for s, f in depth if s <= 17.0)

        def gain(values):
            return [100 * (reference - f) / reference for f in values]

        breadth = breadth_curve([r for r in breadth_rows if r["instance"] == name])
        offset = breadth[-1][0] if breadth else 0.0
        drawn = [("breadth (20 s calls)", ORANGE, breadth)]
        for arm, color, shift in (("depth", BLUE, 0.0), ("breadth+depth", AQUA, offset)):
            points = [(float(r["seconds"]) + shift, float(r["best"])) for r in curves
                      if r["instance"] == name and r["arm"] == arm]
            end = [float(r["seconds"]) + shift for r in summary if r["instance"] == name and r["arm"] == arm]
            if points and end:                 # hold the last value until the run ended
                points.append((end[0], points[-1][1]))
            drawn.append((arm, color, points))
        shown = []
        for label, color, points in drawn:
            if points:
                values = gain([f for _, f in points])
                ax.step([s for s, _ in points], values, where="post", color=color, label=label, zorder=3)
                shown += values
        # early iterates are far worse; show the last few % around the reference
        ax.set_ylim(max(min(shown), -3.0) - 0.2, max(max(shown), 0.0) + 0.3)
        ax.set_xlim(left=1.0)
        ax.axhline(0, color=TEXT, linewidth=1)
        ax.axvline(17.0, color=TEXT_2, linewidth=0.8, linestyle=":")
        ax.set_xscale("log")
        ax.set_xlabel("total compute (s, log scale; dotted = 17 s, the 20 s solver's return)")
        ax.set_ylabel("gain vs reviewed 20 s (%)")
        ax.set_title(name, loc="left", fontsize=10, color=TEXT)
        style(ax)
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower right")
    save(fig, figures / "depth.png", top=0.80)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instances", nargs="+", default=list(DEFAULT_INSTANCES))
    parser.add_argument("--budget", type=float, default=300.0)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        measure(tables, args.instances, args.budget)
    plot(tables, figures)


if __name__ == "__main__":
    main()
