"""One 5 s run of the reviewed solver with a chosen start, in this (fresh) process; prints one JSON line.

    python -B experiments/starts/08-start-ideas/probe.py <instance.npz> <start>

Only the start changes. Warm-up, GNC, polish and the short lift are the reviewed solver's
(solvers/final/combined_solver.py), swapped in through its wrap_recipe hook; no solver file
changes. The start's time counts toward the 5 s, as in the graded solver.

Starts (all exist in solvers/initialization/ except affine):
  reviewed     the solver's own: hop-count MDS on collinear anchors (B), else rubber band + spread
  hop_mds      hop-count MDS on every instance
  rubber_band  rubber band + spread on every instance
  trust_aware  the reviewed choice on edges the graph detectors trust (gnc_v5_lbfgsb_trust_initializer)
  trusted_mds  MDS-MAP with shortest paths over d / trust
  affine       the reviewed start, then the 2-D affine map of the free nodes (6 numbers) that
               minimizes the graded objective (Powell, at most 600 evaluations)

Added after the start scan (landmark_scan.py):
  trusted_lmds trusted_mds with shortest paths from 400 landmarks only (landmark_trusted_mds.py)
"""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import SOLVERS  # noqa: E402,F401  (puts solvers/ and course_package/ on the path)

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import final.combined_solver as combined  # noqa: E402
import problem  # noqa: E402
from final.gnc_pipeline import CONFIG  # noqa: E402
from initialization.hop_mds import hop_mds_start  # noqa: E402
from initialization.rubber_band import spread_rubber_band_start  # noqa: E402
from initialization.trust_aware import trust_aware_start  # noqa: E402
from initialization.trusted_starts import trusted_mds_init  # noqa: E402
from experiments.pipelines.synthetic import position_error  # noqa: E402
from landmark_trusted_mds import landmark_trusted_mds  # noqa: E402  (this folder)

BUDGET = 5.0
STARTS = ("reviewed", "hop_mds", "rubber_band", "trust_aware", "trusted_mds", "affine")
NEW_STARTS = ("trusted_lmds",)


def affine_fit(param, x, max_evals=600):
    """x with its free nodes mapped by the affine map (about their centroid) of lowest graded objective."""
    free = param.free
    center = x[free].mean(axis=0)

    def apply(v):
        a = np.array([[1 + v[0], v[1]], [v[2], 1 + v[3]]])
        y = x.copy()
        y[free] = (x[free] - center) @ a.T + center + v[4:6]
        return problem.project(y, param)

    best = minimize(lambda v: param.objective(apply(v)), np.zeros(6), method="Powell",
                    options={"maxfev": max_evals, "xtol": 1e-4})
    return apply(best.x)


def start_function(name, reviewed):
    """(model, budget) -> x for a start name; `reviewed` is the solver's own start."""
    if name == "reviewed":
        return reviewed
    if name == "hop_mds":
        return lambda m, b: hop_mds_start(m.param, deadline=b.deadline)
    if name == "rubber_band":
        return lambda m, b: spread_rubber_band_start(m.param, b)
    if name == "trust_aware":
        return lambda m, b: trust_aware_start(m, b, fallback=reviewed, spread_min=CONFIG["spread_min"])
    if name == "trusted_mds":
        return trusted_mds_init
    if name == "trusted_lmds":
        return lambda m, b: landmark_trusted_mds(m.param, deadline=b.deadline)
    if name == "affine":
        return lambda m, b: affine_fit(m.param, reviewed(m, b))
    raise ValueError(f"unknown start {name!r}")


def with_start(name, record):
    """A wrap_recipe that swaps the start and records when it ended and its objective."""
    def wrap(recipe):
        def build(model, limit):
            reviewed, steps = recipe(model, limit)
            chosen = start_function(name, reviewed)

            def initialize(m, b):
                x = chosen(m, b)
                record.update(start_seconds=round(perf_counter() - record["started"], 3),
                              start_objective=m.param.objective(problem.project(x, m.param)))
                return x
            return initialize, steps
        return build
    return wrap


def probe(path, start):
    param = problem.load(path)
    record = {"started": perf_counter()}
    x, _ = combined.run(param, BUDGET, wrap_recipe=with_start(start, record))
    seconds = perf_counter() - record.pop("started")
    x = problem.project(x, param)
    out = {"instance": Path(path).stem, "start": start, "seconds": round(seconds, 3),
           "objective": param.objective(x), **record}
    if param.x_true is not None:
        rmse, off, _ = position_error(param, x, param.meta["synthetic"]["radius"])
        out.update(rmse_over_R=rmse, nodes_off_by_R=off)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("instance")
    parser.add_argument("start", choices=STARTS + NEW_STARTS)
    args = parser.parse_args()
    print(json.dumps(probe(args.instance, args.start)))
