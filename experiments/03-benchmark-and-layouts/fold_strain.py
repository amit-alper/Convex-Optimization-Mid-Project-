"""03 Fold strain: are the remaining errors regional (folds, crumples) or scattered?

Process: solvers/trusted_mds_lm.py through the course runner at 20 s on B_1, C_1, D_1. Edges the
ensemble trusts (graph detectors, combined score < 0.3) should almost all fit within Huber delta.
A node's strain is the share of its trusted edges with |residual| > delta.

    python -B experiments/03-benchmark-and-layouts/run.py --only fold_strain              # about 1.5 minutes
    python -B experiments/03-benchmark-and-layouts/run.py --only fold_strain --plot-only
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.common import (  # noqa: E402
    BUDGETS, folder, layout_panel, load, read_csv, run_in_course_runner, save, titled_figure, write_csv,
)

import numpy as np  # noqa: E402

from outliers.context import EdgeContext  # noqa: E402
from outliers.ensemble import score_edges  # noqa: E402
from refinement.recycle import GRAPH_DETECTORS  # noqa: E402

INSTANCES = ("B_1", "C_1", "D_1")
SOLVER = "trusted_mds_lm"
FIELDS = ("instance", "objective", "trusted_edges", "trusted_unfit", "mean_strain", "nodes_strain_over_half")


def strain(param, x):
    trusted = score_edges(EdgeContext(param), list(GRAPH_DETECTORS)).combined < 0.3
    unfit = trusted & (np.abs(param.residuals(x)) > param.delta)
    incident = np.bincount(param.edges[trusted].ravel(), minlength=param.n)
    bad = np.bincount(param.edges[unfit].ravel(), minlength=param.n)
    return trusted, unfit, bad / np.maximum(incident, 1)


def measure(tables):
    rows = []
    for name in INSTANCES:
        param = load(name)
        x, objective, status = run_in_course_runner(SOLVER, name, BUDGETS["long"])
        np.save(tables / f"{SOLVER}-{name}-20s.npy", x)
        trusted, unfit, node_strain = strain(param, x)
        rows.append({"instance": name, "objective": objective, "trusted_edges": int(trusted.sum()),
                     "trusted_unfit": int(unfit.sum()), "mean_strain": float(node_strain.mean()),
                     "nodes_strain_over_half": float(np.mean(node_strain > 0.5))})
        print(rows[-1], flush=True)
    return rows


def plot(rows, tables, figures):
    for row in rows:
        name = row["instance"]
        param = load(name)
        x = np.load(tables / f"{SOLVER}-{name}-20s.npy")
        _, unfit, node_strain = strain(param, x)
        fig, axes = titled_figure(
            f"03  {name}: where trusted edges stay unfit (trusted_mds_lm, 20 s)",
            "Process: trusted_mds_lm.py through the course runner at 20 s. Node shade: share of the node's trusted "
            "edges with |residual| > delta (darker = more strain). Red: those unfit trusted edges.",
            size=(9, 8.2) if name != "B_1" else (13, 4.4))
        layout_panel(axes[0, 0], param, x,
                     f"objective {float(row['objective']):.4g}   unfit trusted edges "
                     f"{row['trusted_unfit']}/{row['trusted_edges']}",
                     highlight=unfit, highlight_label="trusted edge, |r| > delta",
                     node_values=node_strain, node_label="node strain")
        if name == "B_1":
            axes[0, 0].set_ylim(0.38, 0.62)
        axes[0, 0].legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, -0.06), ncols=2)
        save(fig, figures / f"strain-{name}-20s.png", top=0.88)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        write_csv(tables / "strain.csv", measure(tables), FIELDS)
    plot(read_csv(tables / "strain.csv"), tables, figures)


if __name__ == "__main__":
    main()
