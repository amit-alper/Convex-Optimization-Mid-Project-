"""One 5 s run of the reviewed solver from a chosen start, in this (fresh) process; saves x, prints JSON.

    python -B experiments/validation/synthetic-data/start_probe.py <instance.npz> reviewed   <out.npy>
    python -B experiments/validation/synthetic-data/start_probe.py <instance.npz> truth_full  <out.npy>
    python -B experiments/validation/synthetic-data/start_probe.py <instance.npz> truth_local <out.npy>

Variants (all through the reviewed solver's own code, solvers/gnc_v5_lbfgsb_combined_lifting.py):
  reviewed     the solver as graded: its own start, warm-up, GNC, polish, short lift
  truth_full   the same recipe, but started from x_true plus Gaussian noise of 0.1 R per coordinate
  truth_local  only the final L-BFGS-B polish, started from x_true: the local minimum next to the truth

The start is swapped through the solver's wrap_recipe hook; no solver file changes. Used by accuracy.py.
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

import gnc_v5_lbfgsb_combined_lifting as combined  # noqa: E402
import gnc_v5_lbfgsb_short_lifting as short  # noqa: E402
import problem  # noqa: E402
from gnc_v5_lbfgsb import run as run_lbfgsb  # noqa: E402

BUDGET = 5.0
START_NOISE_PER_R = 0.1
VARIANTS = ("reviewed", "truth_full", "truth_local")


def start_from(x_start, keep_steps):
    """A wrap_recipe that replaces the solver's start by x_start and keeps only its last `keep_steps` steps."""
    def wrap(recipe):
        def build(model, limit):
            _initialize, steps = recipe(model, limit)
            return (lambda m, b: x_start.copy()), steps[-keep_steps:] if keep_steps else steps
        return build
    return wrap


def probe(path, variant, seed=0):
    param = problem.load(path)
    radius = param.meta["synthetic"]["radius"]
    started = perf_counter()
    if variant == "reviewed":
        x, _ = combined.run(param, BUDGET)
    elif variant == "truth_full":
        rng = np.random.default_rng(seed)
        x_start = param.x_true + START_NOISE_PER_R * radius * rng.standard_normal(param.x_true.shape)
        x_start[param.anchor] = param.anchor_pos
        x, _ = combined.run(param, BUDGET, wrap_recipe=start_from(np.clip(x_start, 0, 1), None))
    elif variant == "truth_local":
        x, _ = run_lbfgsb(param, BUDGET, polish=short.polish_planar, wrap_recipe=start_from(param.x_true, 1))
    else:
        raise ValueError(f"unknown variant {variant!r}")
    seconds = perf_counter() - started
    return problem.project(x, param), seconds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("instance")
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("output", help=".npy path for the returned positions")
    args = parser.parse_args()
    x, seconds = probe(args.instance, args.variant)
    np.save(args.output, x)
    print(json.dumps({"variant": args.variant, "seconds": round(seconds, 3)}))
