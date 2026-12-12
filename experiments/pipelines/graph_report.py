"""Report truth-free graph properties of the public instances, optionally against solver results.

Without solvers: connectivity, reach from the anchors, and triangle-inequality violations.
With solvers (run through the course runner, as in grading): each solution's objective, which
edges it treats as outliers compared with the triangle flags, and where pairs of solutions
disagree. Writes Markdown to standard output.
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS

sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))

from graph.agreement import edge_losses, node_displacement, residual_outliers  # noqa: E402
from graph.structure import (  # noqa: E402
    anchor_hops, component_labels, degrees, seed_triangle, trilateration_rounds,
)
from graph.triangles import triangle_scores  # noqa: E402


def percent(part, whole):
    return f"{100.0 * part / whole:.1f}%" if whole else "n/a"


def mean_or_na(values, digits=1):
    return f"{np.mean(values):.{digits}f}" if len(values) else "n/a"


class InstanceGraph:
    """Every truth-free property of one instance, computed once."""

    def __init__(self, param, tolerance=0.0, flag=0.5):
        n, edges, anchors = param.n, param.edges, param.anchor
        self.param = param
        self.free = param.free
        self.degree = degrees(n, edges)
        self.components = len(np.unique(component_labels(n, edges)))
        self.hops = anchor_hops(n, edges, anchors)
        self.anchor_rounds = trilateration_rounds(n, edges, anchors, param.q)
        self.scores = triangle_scores(n, edges, param.dist, tolerance)
        self.rounds = self.chain(None)
        self.flagged = self.scores.flagged(flag)
        kept = ~self.flagged
        labels = component_labels(n, edges, kept)
        self.kept_largest = np.bincount(labels).max()
        self.kept_hops = anchor_hops(n, edges, anchors, kept)
        self.kept_rounds = self.chain(kept)
        # Share of each node's edges that are flagged.
        incident = np.bincount(edges.ravel(), minlength=n)
        flagged_ends = np.bincount(edges[self.flagged].ravel(), minlength=n)
        self.flagged_share = flagged_ends / np.maximum(incident, 1)

    def chain(self, keep):
        """Trilateration rounds grown from the best seed triangle over the kept edges (all -1 if none)."""
        p = self.param
        seed = seed_triangle(p.n, p.edges, self.scores.triangles, keep)
        if seed is None:
            return np.full(p.n, -1)
        return trilateration_rounds(p.n, p.edges, seed, p.q, keep)


def connectivity_row(name, g):
    p, free = g.param, g.free
    reachable = g.hops[free] >= 0
    return [
        name, p.n, len(p.edges), len(p.anchor), f"{g.degree.mean():.1f}",
        int(np.sum(g.degree[free] <= p.q)), g.components,
        int(g.hops[free].max()) if reachable.all() else "unreachable",
        mean_or_na(g.hops[free][reachable]),
        percent(np.sum(g.anchor_rounds[free] >= 0), len(free)),
        percent(np.sum(g.rounds >= 0), p.n), int(g.rounds.max()),
    ]


def triangle_row(name, g):
    s, free = g.scores, g.free
    return [
        name, len(s.triangles), percent(s.violated.sum(), len(s.violated)),
        percent(np.sum(s.count == 0), len(s.count)), percent(g.flagged.sum(), len(g.flagged)),
        percent(g.kept_largest, g.param.n), percent(np.sum(g.kept_hops[free] >= 0), len(free)),
        percent(np.sum(g.kept_rounds >= 0), g.param.n), int(g.kept_rounds.max()),
    ]


def solution_row(name, solver, g, x, objective):
    outliers = residual_outliers(g.param, x)
    losses = edge_losses(g.param, x)
    flagged = g.flagged
    return [
        name, solver, f"{objective:.6g}", percent(outliers.sum(), len(outliers)),
        percent(np.sum(outliers & flagged), flagged.sum()),
        percent(np.sum(outliers & ~flagged), np.sum(~flagged)),
        percent(losses[flagged].sum(), losses.sum()),
    ]


def agreement_row(name, first, second, g, x, y):
    free = g.free
    moved = node_displacement(x, y)[free]
    scale = float(np.median(g.param.dist))
    far = moved > scale
    share = g.flagged_share[free]
    return [
        name, f"{first} vs {second}", f"{np.median(moved):.3g}", f"{np.percentile(moved, 90):.3g}",
        percent(far.sum(), len(far)), mean_or_na(g.hops[free][far]), mean_or_na(g.hops[free]),
        mean_or_na(100 * share[far]) + ("%" if far.any() else ""), f"{100 * share.mean():.1f}%",
    ]


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


CONNECTIVITY = (
    "Instance", "Nodes", "Edges", "Anchors", "Mean degree", "Free nodes with degree <= q",
    "Components", "Max hops to anchor", "Mean hops", "Trilaterable from anchors",
    "Trilaterable from seed triangle", "Chain rounds",
)
TRIANGLES = (
    "Instance", "Triangles", "Violated triangles", "Edges in no triangle", "Flagged edges",
    "Largest component without flagged", "Anchor-reachable without flagged",
    "Trilaterable from seed without flagged", "Chain rounds without flagged",
)
SOLUTIONS = (
    "Instance", "Solver", "Objective", "Outlier edges", "Outliers among flagged",
    "Outliers among unflagged", "Objective share of flagged",
)
AGREEMENT = (
    "Instance", "Pair", "Median displacement", "90th pct displacement", "Nodes apart",
    "Mean hops (apart)", "Mean hops (all free)", "Flagged share of edges (apart)",
    "Flagged share of edges (all free)",
)


def run_solvers(problem, param, instance, solvers, budget):
    """Run each solver as the grader does; return {label: projected positions or None}, objectives, notes."""
    from common.runner import run, value

    positions, objectives, notes = {}, {}, []
    for solver in solvers:
        label = solver.stem
        result = run(str(solver), "problem", str(instance), budget, root=str(COURSE))
        objective = value(problem, param, result)
        if objective is None:
            notes.append(f"- {instance.name} {label}: status {result['status']}, no positions")
            continue
        positions[label] = problem.project(result["x"], param)
        objectives[label] = objective
    return positions, objectives, notes


def report(instances, solvers=(), budget=None, tolerance=0.0, flag=0.5):
    import problem

    connectivity, triangle_rows, solution_rows, agreement_rows, notes = [], [], [], [], []
    for instance in instances:
        param = problem.load(instance)
        name = instance.stem
        g = InstanceGraph(param, tolerance, flag)
        connectivity.append(connectivity_row(name, g))
        triangle_rows.append(triangle_row(name, g))
        if not solvers:
            continue
        positions, objectives, failed = run_solvers(problem, param, instance, solvers, budget)
        notes += failed
        for label, x in positions.items():
            solution_rows.append(solution_row(name, label, g, x, objectives[label]))
        for first, second in combinations(positions, 2):
            agreement_rows.append(agreement_row(name, first, second, g, positions[first], positions[second]))

    parts = [
        "# Measurement-graph report",
        "",
        f"Triangle tolerance {tolerance:g} (relative slack). An edge is *flagged* when at least "
        f"{flag:g} of its triangles violate the triangle inequality. No ground truth is used.",
        "",
        "## Connectivity",
        "",
        table(CONNECTIVITY, connectivity),
        "",
        "## Triangle inequality",
        "",
        table(TRIANGLES, triangle_rows),
    ]
    if solvers:
        parts += [
            "",
            f"## Solutions ({budget:g} s budget)",
            "",
            "An *outlier edge* has |r| above Huber delta (or 3 robust standard deviations for the "
            "squared loss) at the projected solution.",
            "",
            table(SOLUTIONS, solution_rows),
        ]
        if agreement_rows:
            parts += [
                "",
                "## Agreement between solutions",
                "",
                "Nodes are *apart* when their positions differ by more than the median measured distance.",
                "",
                table(AGREEMENT, agreement_rows),
            ]
        if notes:
            parts += ["", "Failed runs:", ""] + notes
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", metavar="NAME.npz", help="public instance filenames")
    parser.add_argument("--solvers", nargs="+", type=Path, default=[], help="solver .py files to compare")
    parser.add_argument("--run", choices=("short", "long"), default="short", help="time limit for --solvers")
    parser.add_argument("--tolerance", type=float, default=0.0, help="relative triangle slack treated as noise")
    parser.add_argument("--flag", type=float, default=0.5, help="violated-triangle fraction that flags an edge")
    args = parser.parse_args()

    public = {path.name: path for path in sorted((COURSE / "public").glob("*.npz"))}
    names = args.only or list(public)
    unknown = [name for name in names if name not in public]
    if unknown:
        parser.error(f"unknown public instance(s): {', '.join(unknown)}")
    for solver in args.solvers:
        if solver.suffix != ".py" or not solver.is_file():
            parser.error(f"expected an existing solver .py file, got {solver}")
    if args.tolerance < 0 or not 0 < args.flag <= 1:
        parser.error("--tolerance must be >= 0 and --flag in (0, 1]")

    budget = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"][args.run]
    sys.stdout.write(report([public[name] for name in names], args.solvers, budget, args.tolerance, args.flag))


if __name__ == "__main__":
    main()
