"""01 Graph structure: triangle flags, connectivity, and how the baselines fit.

    python -B experiments/graph-and-outliers/01-graph-and-outliers/run.py --only graph_structure              # about 3 minutes (runs both baselines)
    python -B experiments/graph-and-outliers/01-graph-and-outliers/run.py --only graph_structure --plot-only  # redraw figures from the saved tables
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, BUDGETS, PUBLIC, TEXT, folder, grouped_bars, load, read_csv, save, titled_figure, write_csv,
)

import numpy as np  # noqa: E402

from experiments.pipelines.graph_report import InstanceGraph, report  # noqa: E402

INSTANCES = [f"{kind}_{i}" for kind in "ABCD" for i in (1, 2, 3)]
STATED_WRONG = {"A": 0.0, "B": 0.3, "C": 0.3, "D": 0.4}          # handout, p. 7
FIELDS = ("instance", "stated_wrong", "flagged", "violated_triangles", "max_hops", "chain_rounds",
          "chain_coverage_all", "chain_coverage_without_flagged")


def measure():
    rows = []
    for name in INSTANCES:
        param = load(name)
        g = InstanceGraph(param)
        rows.append({
            "instance": name,
            "stated_wrong": STATED_WRONG[name[0]],
            "flagged": float(g.flagged.mean()),
            "violated_triangles": float(g.scores.violated.mean()),
            "max_hops": int(g.hops[param.free].max()),
            "chain_rounds": int(g.rounds.max()),
            "chain_coverage_all": float(np.mean(g.rounds >= 0)),
            "chain_coverage_without_flagged": float(np.mean(g.kept_rounds >= 0)),
        })
    return rows


def plot(rows, figures):
    names = [row["instance"] for row in rows]
    fig, axes = titled_figure(
        "01  Triangle flags track the stated wrong-distance rate",
        "Process: experiments.pipelines.graph_report on each public instance (measured distances only, no solver). "
        "Flagged = at least half of the edge's triangles violate the triangle inequality.",
    )
    grouped_bars(axes[0, 0], names, [
        ("flagged edges (from the data)", BLUE, [float(r["flagged"]) * 100 for r in rows]),
        ("wrong distances stated in the handout", AQUA, [float(r["stated_wrong"]) * 100 for r in rows]),
    ], ylabel="% of edges")
    save(fig, figures / "flagged-vs-stated.png")

    fig, axes = titled_figure(
        "01  Removing flagged edges breaks trilateration",
        "Process: grow a trilateration chain from the best seed triangle (a node joins once it has 3 placed "
        "neighbors), over all edges and over the edges left after removing the flagged ones.",
    )
    grouped_bars(axes[0, 0], names, [
        ("all edges", BLUE, [float(r["chain_coverage_all"]) * 100 for r in rows]),
        ("without flagged edges", AQUA, [float(r["chain_coverage_without_flagged"]) * 100 for r in rows]),
    ], ylabel="% of nodes placed by trilateration")
    save(fig, figures / "trilateration-coverage.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        write_csv(tables / "graph-properties.csv", measure(), FIELDS)
        paths = [PUBLIC / f"{name}.npz" for name in INSTANCES]
        (tables / "graph-report.md").write_text(report(paths), encoding="utf-8")
        baselines = [Path("solvers/baselines/mds_pgd.py"), Path("solvers/baselines/levenberg_marquardt.py")]
        (tables / "graph-report-baselines-5s.md").write_text(
            report(paths, baselines, BUDGETS["short"]), encoding="utf-8")
    plot(read_csv(tables / "graph-properties.csv"), figures)


if __name__ == "__main__":
    main()
