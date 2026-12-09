"""10 part course: the reviewed solver against the no-LM-polish arm, as graded (course runner).

Both solvers run through the course runner (fresh process, one CPU thread), on the 12 public
instances (A as a no-regression guard), `--repeats` passes. In each pass both arms run back to back on an
instance, the arm order alternating with the pass, so a pair shares the machine's state. Score: the
paired change, % by which the arm's objective is above (+) or below (-) the reviewed one in the same pass.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/10-no-lm-polish/run.py --only course
    options: --instances B_1 ...  --budgets 5 20  --repeats 5
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, COURSE, ORANGE, PUBLIC, SOLVERS, TEXT, folder, load, read_csv, save, style, titled_figure,
    write_csv,
)

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ARMS = {"reviewed": SOLVERS / "gnc_v5_lbfgsb_combined_lifting.py", "no_lm": SOLVERS / "gnc_v5_lbfgsb_no_lm_polish.py"}
INSTANCES = ("A_1", "A_2", "A_3", "B_1", "B_2", "B_3", "C_1", "C_2", "C_3", "D_1", "D_2", "D_3")
FIELDS = ("instance", "budget_s", "repeat", "arm", "objective", "seconds", "status")
TIE_PCT = 0.01        # the course's tie tolerance
COLORS = {"A": TEXT, "B": BLUE, "C": ORANGE, "D": AQUA}


def course_run(arm, instance, budget):
    """(objective or None, seconds, status) of one graded run."""
    import problem
    from common.runner import run, value

    result = run(str(ARMS[arm]), "problem", str(PUBLIC / f"{instance}.npz"), budget, root=str(COURSE))
    return value(problem, load(instance), result), result["time"], result["status"]


def measure(tables, instances, budgets, repeats):
    path = tables / "course.csv"
    keep = lambda r: not (r["instance"] in instances and float(r["budget_s"]) in budgets)  # noqa: E731
    rows = [r for r in read_csv(path) if keep(r)] if path.exists() else []
    for repeat in range(repeats):
        arms = list(ARMS) if repeat % 2 == 0 else list(ARMS)[::-1]
        for name in instances:
            for budget in budgets:
                for arm in arms:
                    objective, seconds, status = course_run(arm, name, budget)
                    rows.append({"instance": name, "budget_s": budget, "repeat": repeat, "arm": arm,
                                 "objective": "" if objective is None else objective,
                                 "seconds": "" if seconds is None else round(seconds, 3), "status": status})
                    shown = "none" if objective is None else f"{objective:.6e}"
                    print(f"pass {repeat} {name} {budget:4g}s {arm:<12} {shown}  {status}", flush=True)
                write_csv(path, rows, FIELDS)


def paired_changes(rows):
    """{(instance, budget): [% change of no_lm against reviewed, one per pass]}."""
    runs = {}
    for r in rows:
        if r["status"] == "ok" and r["objective"]:
            runs[(r["instance"], r["budget_s"], r["repeat"], r["arm"])] = float(r["objective"])
    changes = {}
    for (name, budget, repeat, arm), value in runs.items():
        reviewed = runs.get((name, budget, repeat, "reviewed"))
        if arm == "no_lm" and reviewed:
            changes.setdefault((name, budget), []).append(100.0 * (value / reviewed - 1.0))
    return changes


def summarize(tables, rows):
    changes = paired_changes(rows)
    lines = ["| Instance | Budget | Reviewed median | No-LM median | Paired change, median (range) | "
             "Arm better / tie / worse | not ok |", "|---|---|---|---|---|---|---|"]
    summary = []
    for (name, budget), values in sorted(changes.items(), key=lambda kv: (float(kv[0][1]), kv[0][0])):
        medians = {arm: float(np.median([float(r["objective"]) for r in rows if r["instance"] == name
                                         and r["budget_s"] == budget and r["arm"] == arm and r["objective"]]))
                   for arm in ARMS}
        better = sum(v < -TIE_PCT for v in values)
        worse = sum(v > TIE_PCT for v in values)
        bad = sum(r["status"] != "ok" for r in rows if r["instance"] == name and r["budget_s"] == budget)
        summary.append({"instance": name, "budget_s": budget, "change_median": float(np.median(values)),
                        "change_min": min(values), "change_max": max(values), "better": better,
                        "tie": len(values) - better - worse, "worse": worse, "not_ok": bad})
        lines.append(f"| {name} | {float(budget):g} s | {medians['reviewed']:.4e} | {medians['no_lm']:.4e} | "
                     f"{np.median(values):+.2f}% ({min(values):+.2f} to {max(values):+.2f}) | "
                     f"{better} / {len(values) - better - worse} / {worse} | {bad} |")
    lines += ["", "Paired change: % by which the no-LM objective is above (+) or below (-) the reviewed "
              f"one in the same pass. Tie: within {TIE_PCT}%.", ""]
    lines += family_lines(summary, changes)
    if summary:
        write_csv(tables / "course-summary.csv", summary, list(summary[0]))
    (tables / "course.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def family_lines(summary, changes):
    """Per family and budget, the numbers the decision rules in the README use."""
    lines = ["| Family | Budget | Pooled paired change, median | Instances with a better median | not ok |",
             "|---|---|---|---|---|"]
    for budget in sorted({b for _, b in changes}, key=float):
        for family in "ABCD":
            pooled = [v for (name, b), values in changes.items() if b == budget and name[0] == family for v in values]
            mine = [s for s in summary if s["budget_s"] == budget and s["instance"][0] == family]
            if not pooled:
                continue
            ahead = sum(s["change_median"] < -TIE_PCT for s in mine)
            lines.append(f"| {family} | {float(budget):g} s | {np.median(pooled):+.2f}% | {ahead} of {len(mine)} | "
                         f"{sum(s['not_ok'] for s in mine)} |")
    return lines


def plot(tables, figures):
    rows = read_csv(tables / "course.csv")
    summarize(tables, rows)
    changes = paired_changes(rows)
    budgets = sorted({b for _, b in changes}, key=float)
    fig, axes = titled_figure(
        "10  No LM polish vs the reviewed solver, as graded",
        "Process: course runner (fresh process, one CPU thread), both arms back to back in each pass. "
        "One dot per pass: % change of no-LM against reviewed; below 0 = no-LM better.",
        ncols=len(budgets), size=(max(11, 6 * len(budgets)), 4.6))
    for ax, budget in zip(axes[0], budgets):
        names = [n for n in INSTANCES if (n, budget) in changes]
        for k, name in enumerate(names):
            values = changes[(name, budget)]
            ax.scatter(np.full(len(values), k), values, color=COLORS[name[0]], s=22, zorder=3)
            ax.hlines(np.median(values), k - 0.25, k + 0.25, color=TEXT, linewidth=1.5, zorder=4)
        ax.axhline(0, color=TEXT, linewidth=1)
        ax.set_xticks(range(len(names)), names)
        ax.set_title(f"{float(budget):g} s", fontsize=10, color=TEXT)
        ax.set_ylabel("% change against reviewed (same pass)")
        style(ax)
    save(fig, figures / "course.png", top=0.84)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instances", nargs="+", choices=INSTANCES, default=list(INSTANCES))
    parser.add_argument("--budgets", nargs="+", type=float, default=[5.0, 20.0])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        measure(tables, args.instances, args.budgets, args.repeats)
    plot(tables, figures)


if __name__ == "__main__":
    main()
