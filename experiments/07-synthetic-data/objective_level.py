"""07 Objective level: does the reviewed solver see the same difficulty on twins as on public instances?

The reviewed solver (solvers/gnc_v5_lbfgsb_combined_lifting.py) at 5 s, in-process, on every
public instance and on one twin per noise model (pipelines.synthetic.twin, seed 0; wrong distances
uniform on [0, 2R]). Objectives are compared as objective / R_hat^2 (R_hat as in
measurement_model.py), because twins have a slightly different radio range. Also: share of edges
with |r| > delta at the solution (Huber), and on twins, the objective at the true positions and
the position error of the solution in units of R. With collinear anchors (B) the mirror image
across the anchor line fits every distance equally, so the error is also given for the mirrored
solution, and the smaller one counts.

Run with one numerical thread to match the grader:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/07-synthetic-data/run.py --only objective_level   # about 4 minutes
    python -B experiments/07-synthetic-data/run.py --only objective_level --plot-only
"""

import argparse
import importlib.util
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, ORANGE, folder, grouped_bars, load, read_csv, save, titled_figure, write_csv,
)

import numpy as np  # noqa: E402

import gnc_v5_lbfgsb_combined_lifting as reviewed  # noqa: E402
import problem  # noqa: E402
from core.features import anchor_spread  # noqa: E402
from pipelines.synthetic import to_instance, twin  # noqa: E402

_spec = importlib.util.spec_from_file_location("measurement_model", Path(__file__).with_name("measurement_model.py"))
_model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_model)
range_estimate = _model.range_estimate

INSTANCES = [f"{kind}_{i}" for kind in "ABCD" for i in (1, 2, 3)]
NOISE_KINDS = ("additive", "multiplicative")
BUDGET = 5.0
SOURCES = ("public",) + NOISE_KINDS
COLORS = dict(zip(SOURCES, (BLUE, ORANGE, AQUA)))
FIELDS = ("instance", "family", "source", "runtime_s", "objective", "normalized_objective", "share_beyond_delta",
          "objective_at_truth", "objective_over_truth", "rmse_over_R", "nodes_off_by_R", "mirrored")


def mirror_across_anchor_line(x, param):
    """Reflection of x across the least-squares line through the anchors."""
    center = param.anchor_pos.mean(axis=0)
    direction = np.linalg.svd(param.anchor_pos - center)[2][0]
    offset = x - center
    along = offset @ direction
    return center + 2 * along[:, None] * direction - offset


def solve(param):
    start = perf_counter()
    x = problem.project(reviewed.solver(param, BUDGET), param)
    return x, perf_counter() - start


def row_for(name, source, param):
    x, runtime = solve(param)
    objective = param.objective(x)
    r_hat = range_estimate(param)
    residuals = param.residuals(x)
    row = {"instance": name, "family": name[0], "source": source, "runtime_s": runtime, "objective": objective,
           "normalized_objective": objective / r_hat ** 2,
           "share_beyond_delta": float(np.mean(np.abs(residuals) > param.delta)) if param.loss == "huber" else "",
           "objective_at_truth": "", "objective_over_truth": "", "rmse_over_R": "", "nodes_off_by_R": "",
           "mirrored": ""}
    if param.x_true is not None:
        truth = param.objective(param.x_true)
        candidates = {False: x}
        if anchor_spread(param) < 0.1:
            candidates[True] = mirror_across_anchor_line(x, param)
        errors = {k: np.linalg.norm(c - param.x_true, axis=1) / r_hat for k, c in candidates.items()}
        mirrored = min(errors, key=lambda k: np.mean(errors[k] ** 2))
        error = errors[mirrored]
        row.update(objective_at_truth=truth, objective_over_truth=objective / truth,
                   rmse_over_R=float(np.sqrt(np.mean(error ** 2))), nodes_off_by_R=float(np.mean(error > 1)),
                   mirrored=int(mirrored))
    return row


def measure():
    rows = []
    for name in INSTANCES:
        public = load(name)
        rows.append(row_for(name, "public", public))
        for noise in NOISE_KINDS:
            rows.append(row_for(name, noise, to_instance(twin(public, 0, noise_kind=noise))))
        print("  " + "  ".join(f"{r['source']} {r['normalized_objective']:.4g}" for r in rows[-3:]) + f"  ({name})",
              flush=True)
    return rows


def summary(rows):
    keys = ("normalized_objective", "share_beyond_delta", "objective_over_truth", "rmse_over_R", "nodes_off_by_R",
            "mirrored", "runtime_s")
    lines = ["| instance | source | " + " | ".join(keys) + " |", "|---|---|" + "---:|" * len(keys)]
    for r in rows:
        values = [f"{float(r[k]):.3g}" if r[k] != "" else "" for k in keys]
        lines.append(f"| {r['instance']} | {r['source']} | " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def plot(rows, figures):
    fig, axes = titled_figure(
        "07  Reviewed solver at 5 s: public instances against their twins",
        "Process: gnc_v5_lbfgsb_combined_lifting in-process, 5 s, one run per instance; twins seed 0, wrong "
        "distances uniform on [0, 2R]. Objective divided by R_hat squared.",
        ncols=2, size=(14, 4.6))
    groups = INSTANCES
    for ax, key, label in ((axes[0][0], "normalized_objective", "objective / R_hat^2"),
                           (axes[0][1], "share_beyond_delta", "share of edges with |r| > delta")):
        series = []
        for source in SOURCES:
            values = {r["instance"]: r[key] for r in rows if r["source"] == source}
            series.append((source, COLORS[source], [float(values[g]) if values[g] != "" else 0.0 for g in groups]))
        grouped_bars(ax, groups, series, ylabel=label)
        if key == "normalized_objective":
            ax.set_yscale("log")
    save(fig, figures / "objective-level.png", top=0.82)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    if not args.plot_only:
        write_csv(tables / "objective-level.csv", measure(), FIELDS)
    rows = read_csv(tables / "objective-level.csv")
    text = summary(rows)
    (tables / "objective-level.md").write_text(text, encoding="utf-8")
    print(text)
    plot(rows, figures)


if __name__ == "__main__":
    main()
