"""09 arm: the reviewed solver with a second start, trusted MDS, and the better warmed start kept.

The arm changes only the start of the reviewed combined solver
(solvers/gnc_v5_lbfgsb_combined_lifting.py), through its wrap_recipe hook. On Huber instances:

    1. reviewed start, then the reviewed squared warm-up, on the full budget (as in the reviewed solver)
    2. in at most SECOND_SHARE of the time left: edge trust, trusted MDS (MDS-MAP with shortest
       paths over d / trust), then the same warm-up; skipped when trusted MDS's own time estimate
       does not fit that share (checked first, so a skip costs nothing) or its guard gives up later
    3. keep the start with the lower official objective after warm-up; GNC, polish and lifting
       run once, from that point (the warm-up step is removed from the steps, so it is not paid twice)

The reviewed start goes first and gets the time it gets in the reviewed solver, so the arm can only
lose the GNC/polish/lift time that step 2 takes. Squared-loss instances (A) run the reviewed solver.

This file is three things:
  - the arm's solver for the course runner: solver(param, max_time)
  - wrap(record=None): the wrap_recipe; `record` (a dict) receives what step 2 did
  - a probe: `python -B experiments/exploration/better-starts/best_of_two.py <instance.npz> <budget>`
    runs the arm once in this (fresh) process and prints one JSON line with the choice

Why not initialization/trusted_starts.best_of_starts as it is: it gives every start an equal slice of
half the time left, so the reviewed start would get a quarter of the time and could be cut short
(C_1's reviewed start plus warm-up takes about 1.3 s, a quarter of 5 s is about 1.1 s). The
trust-initializer follow-up (tag research/trust-initializer-fixed-work) recommends this order:
reviewed first with its offers kept, the second start bounded, and one GNC from the chosen point.
"""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT / "course_package", ROOT / "solvers", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402

import gnc_v5_lbfgsb_combined_lifting as combined  # noqa: E402
import problem  # noqa: E402
from core.trust import edge_trust  # noqa: E402
from initialization.mds import EMBED_SECONDS_PER_PAIR, MIN_STAGE_TIME, PATH_SECONDS_PER_WORK_UNIT  # noqa: E402
from initialization.trusted_mds import trusted_mds_start  # noqa: E402

SECOND_SHARE = 0.5          # the second start may use at most this share of the time left after the first
WARMUP_PREFIX = "warmup"    # name of the reviewed warm-up step in the recipe ("warmup (squared)")


def wrap(record=None):
    """A wrap_recipe for the combined solver; `record` (dict or None) gets the choice details."""
    record = {} if record is None else record

    def wrapper(build):
        def recipe(model, max_time):
            reviewed_start, steps = build(model, max_time)
            if model.param.loss != "huber":
                return reviewed_start, steps
            warmups = [step for name, step in steps if name.startswith(WARMUP_PREFIX)]
            if len(warmups) != 1:
                raise RuntimeError("expected exactly one warm-up step in the reviewed recipe")
            rest = [(name, step) for name, step in steps if not name.startswith(WARMUP_PREFIX)]
            return best_of_two(reviewed_start, warmups[0], record), rest
        return recipe

    return wrapper


def best_of_two(reviewed_start, warmup, record):
    """initialize(model, budget): reviewed start + warm-up, then trusted MDS + warm-up if it fits."""
    def initialize(model, budget):
        param = model.param
        x_a = warmup(model, reviewed_start(model, budget), budget)
        f_a = score(budget.offer(x_a, "warmup (reviewed start)"))
        record.update(reviewed_f=f_a, reviewed_end_s=round(budget.elapsed(), 3), trusted_f=None,
                      trusted_status="not run", trusted_end_s=None)

        second = budget.share(SECOND_SHARE)
        if second.remaining() < trusted_mds_estimate(param):
            record.update(choice="reviewed", trusted_status="does not fit")
            return x_a
        trust = edge_trust(param)
        x_b = trusted_mds_start(param, trust, deadline=second.deadline)
        if x_b is None:
            record.update(choice="reviewed", trusted_status="time guard", trusted_end_s=round(budget.elapsed(), 3))
            return x_a
        x_b = warmup(model, x_b, second)
        f_b = score(second.offer(x_b, "warmup (trusted MDS start)"))
        record.update(trusted_f=f_b, trusted_end_s=round(budget.elapsed(), 3),
                      trusted_status="ran" if np.isfinite(f_b) else "missed its deadline")
        record["choice"] = "trusted_mds" if f_b < f_a else "reviewed"
        return x_b if f_b < f_a else x_a

    return initialize


def trusted_mds_estimate(param):
    """Seconds trusted MDS's own time guard asks for (initialization/trusted_mds.py), checked
    before edge trust is computed, so a start that cannot fit costs nothing."""
    path_time = max(MIN_STAGE_TIME, PATH_SECONDS_PER_WORK_UNIT * param.n * (param.n + len(param.edges)))
    embed_time = max(MIN_STAGE_TIME, EMBED_SECONDS_PER_PAIR * param.n ** 2)
    return path_time + embed_time


def score(value):
    return np.inf if value is None else float(value)


def run(param, max_time, record=None):
    return combined.run(param, max_time, wrap_recipe=wrap(record))


def solver(param, max_time):
    """The arm as the course runner calls it."""
    return run(param, max_time)[0]


def probe(path, max_time):
    """One run in this process: the choice record, objective and time, as a dict."""
    param = problem.load(path)
    record = {}
    started = perf_counter()
    x, _ = run(param, max_time, record)
    seconds = perf_counter() - started
    objective = param.objective(problem.project(x, param))
    clean = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in record.items()}
    return {"instance": Path(path).stem, "budget_s": max_time, "seconds": round(seconds, 3),
            "objective": objective, **clean}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(json.dumps(probe(sys.argv[1], float(sys.argv[2]))))
