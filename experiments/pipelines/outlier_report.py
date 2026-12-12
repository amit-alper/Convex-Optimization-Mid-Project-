"""Report how each registered outlier detector and their ensemble score the public instances.

No ground truth exists, so the report checks detectors against each other:
  - Votes: share of edges the detector scores (the rest it abstains on).
  - Rank agreement with the ensemble (Spearman, over edges the detector scores).
  - Score >= 0.5 on too-long edges: edges longer than the estimated radio range are almost surely
    wrong (correct distances cannot exceed it), so this is a truth-free recall check on them.
With --solver, one solver runs through the course runner first and its positions feed the
detectors that need positions (large_residual). Writes Markdown to standard output.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))

from outliers.context import EdgeContext  # noqa: E402
from outliers.ensemble import CATEGORY_NAMES, rank_agreement, score_edges  # noqa: E402
from outliers.length_detectors import estimate_range  # noqa: E402
from outliers.registry import DETECTORS  # noqa: E402


def percent(part, whole):
    return f"{100.0 * part / whole:.1f}%" if whole else "n/a"


def number(value, digits=2):
    return "n/a" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def solver_positions(problem, param, instance, solver, budget):
    """Projected positions from one course-runner call, or None if the run failed."""
    from common.runner import run, value

    result = run(str(solver), "problem", str(instance), budget, root=str(COURSE))
    if value(problem, param, result) is None:
        return None
    return problem.project(result["x"], param)


def instance_rows(name, ctx, scores, too_long):
    summary = [name, f"{estimate_range(ctx.dist):.4f}", percent(too_long.sum(), ctx.m)]
    categories = scores.categories()
    summary += [percent(np.sum(categories == k), ctx.m) for k in range(len(CATEGORY_NAMES))]

    detector_rows = []
    columns = [(label, scores.column(label)) for label in scores.names] + [("ensemble", scores.combined)]
    for label, column in columns:
        voted = ~np.isnan(column)
        on_long = column[too_long & voted]
        detector_rows.append([
            name, label, percent(voted.sum(), ctx.m),
            number(np.mean(column[voted]) if voted.any() else None),
            percent(np.sum(column[voted] >= 0.5), voted.sum()),
            number(rank_agreement(column, scores.combined)),
            percent(np.sum(on_long >= 0.5), len(on_long)),
        ])
    return summary, detector_rows


SUMMARY = ("Instance", "Estimated range R", "Too-long edges (> R)") + tuple(
    f"{name.capitalize()}" for name in CATEGORY_NAMES
)
DETECTOR_TABLE = (
    "Instance", "Detector", "Votes", "Mean score", "Score >= 0.5 (of votes)",
    "Rank agreement with ensemble", "Score >= 0.5 on too-long edges",
)


def report(instances, names=None, method="mean", solver=None, budget=None, tolerance=0.0):
    import problem

    summary_rows, detector_rows, notes = [], [], []
    for instance in instances:
        param = problem.load(instance)
        x = None
        if solver is not None:
            x = solver_positions(problem, param, instance, solver, budget)
            if x is None:
                notes.append(f"- {instance.stem}: {solver} failed; position detectors abstain")
        ctx = EdgeContext(param, x=x, tolerance=tolerance)
        scores = score_edges(ctx, names, method=method)
        too_long = ctx.dist > estimate_range(ctx.dist)
        summary, rows = instance_rows(instance.stem, ctx, scores, too_long)
        summary_rows.append(summary)
        detector_rows += rows

    source = f"positions from {solver} ({budget:g} s)" if solver else "no positions (position detectors abstain)"
    parts = [
        "# Outlier-ensemble report",
        "",
        f"Detectors: {', '.join(names or DETECTORS)}. Combination: {method}. Triangle tolerance "
        f"{tolerance:g}. Positions: {source}. Categories: trusted < 0.3 <= uncertain < 0.7 <= suspect.",
        "",
        "## Ensemble categories",
        "",
        table(SUMMARY, summary_rows),
        "",
        "## Detectors",
        "",
        "Edges longer than the estimated radio range are almost surely wrong, so the last column "
        "is a truth-free recall check (trivially high for beyond_range itself).",
        "",
        table(DETECTOR_TABLE, detector_rows),
    ]
    if notes:
        parts += ["", "Failed runs:", ""] + notes
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", metavar="NAME.npz", help="public instance filenames")
    parser.add_argument("--detectors", nargs="+", choices=sorted(DETECTORS), help="detectors (default: all)")
    parser.add_argument("--method", choices=("mean", "max"), default="mean", help="how to combine detectors")
    parser.add_argument("--solver", type=Path, help="solver .py file whose positions feed position detectors")
    parser.add_argument("--run", choices=("short", "long"), default="short", help="time limit for --solver")
    parser.add_argument("--tolerance", type=float, default=0.0, help="relative triangle slack treated as noise")
    args = parser.parse_args()

    public = {path.name: path for path in sorted((COURSE / "public").glob("*.npz"))}
    names = args.only or list(public)
    unknown = [name for name in names if name not in public]
    if unknown:
        parser.error(f"unknown public instance(s): {', '.join(unknown)}")
    if args.solver is not None and (args.solver.suffix != ".py" or not args.solver.is_file()):
        parser.error(f"expected an existing solver .py file, got {args.solver}")
    if args.tolerance < 0:
        parser.error("--tolerance must be >= 0")

    budget = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"][args.run]
    sys.stdout.write(report(
        [public[name] for name in names], args.detectors, args.method, args.solver, budget, args.tolerance,
    ))


if __name__ == "__main__":
    main()
