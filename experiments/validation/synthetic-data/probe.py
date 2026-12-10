"""One run of the reviewed solver in this (fresh) process on an instance file; prints one JSON line.

    python -B experiments/validation/synthetic-data/probe.py results/validation/synthetic-data/instances/C-5000-s0.npz 5
    python -B experiments/validation/synthetic-data/probe.py <instance.npz> 5 --factor 0.5     # a 2x slower machine

The line holds the objective, the solver's seconds, the lift status, when each stage ended (from the
budget log), and the position error against x_true. Used by the stages and slow_machine parts.

--factor N emulates an N times faster machine at 5 s, as in experiment 06 (branch
experiments/headroom-5s-speed, speedup.run_scaled): the reviewed 5 s recipe
(solvers/gnc_v5_lbfgsb_short_lifting.py) with its budget, lift escape and curvature cap all times N.
N = 1 is the reviewed solver itself.
"""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import SOLVERS  # noqa: E402,F401  (puts solvers/ and course_package/ on the path)

import gnc_v5_lbfgsb_combined_lifting as combined  # noqa: E402
import gnc_v5_lbfgsb_short_lifting as short  # noqa: E402
import problem  # noqa: E402
from gnc_v5_lbfgsb import run as run_lbfgsb  # noqa: E402
from gnc_v5_lbfgsb_lifting import finish_lifting  # noqa: E402
from optimizers.dimension_lifting import prepare_lift  # noqa: E402
from optimizers.height_recovery import FINAL_RESERVE_S  # noqa: E402
from pipelines.synthetic import position_error  # noqa: E402

STAGES = ("init", "warmup", "gnc", "polish", "lift")


def run_scaled(param, factor):
    """The reviewed 5 s solver with every time setting times `factor`: (x, budget, lift report)."""
    report = {"status": "no-incumbent"}
    prepare = partial(prepare_lift, curvature_cap_s=short.CURVATURE_CAP_S * factor, lift_share=short.LIFT_SHARE)

    def finish(model, budget):
        finish_lifting(model, budget, report, polish=short.polish_planar, prepare=prepare,
                       cap_s=short.ESCAPE_BUDGET_S * factor, min_remaining_s=FINAL_RESERVE_S)

    x, budget = run_lbfgsb(param, short.OFFICIAL_BUDGET_S * factor, finish=finish, polish=short.polish_planar,
                           reserve_s=short.ESCAPE_BUDGET_S * factor)
    return x, budget, report


def stage_of(tag):
    if tag == "init":
        return "init"
    for stage in ("warmup", "gnc", "polish"):
        if tag.startswith(stage):
            return stage
    return "lift" if ("lift" in tag or "recovery" in tag or "attempt" in tag) else tag


def stage_ends(log):
    """{stage: seconds of its last offered point} and the GNC rounds seen."""
    ends, rounds = {}, set()
    for seconds, tag, _value in log:
        ends[stage_of(tag)] = round(float(seconds), 3)
        if tag.startswith("gnc mu="):
            rounds.add(tag)
    return ends, rounds


def probe(path, budget, factor=1.0):
    param = problem.load(path)
    started = perf_counter()
    if factor == 1.0:
        x, run_budget = combined.run(param, budget)
        report = run_budget.lifting_report
    else:
        if budget != short.OFFICIAL_BUDGET_S:
            raise ValueError("speed emulation is defined for the 5 s budget only")
        x, run_budget, report = run_scaled(param, factor)
    seconds = perf_counter() - started
    x = problem.project(x, param)
    ends, rounds = stage_ends(run_budget.log)
    out = {"instance": Path(path).stem, "budget": budget, "factor": factor, "seconds": round(seconds, 3),
           "objective": param.objective(x), "lift": report.get("status", ""),
           "gnc_rounds": len(rounds), "gnc_reached_mu_1": "gnc mu=1" in rounds,
           **{f"{s}_end": ends.get(s, "") for s in STAGES}}
    if param.x_true is not None:
        radius = param.meta.get("synthetic", {}).get("radius")
        rmse, off, mirrored = position_error(param, x, radius)
        out.update(objective_at_truth=param.objective(param.x_true), rmse_over_R=rmse, nodes_off_by_R=off,
                   mirrored=int(mirrored))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("instance")
    parser.add_argument("budget", type=float)
    parser.add_argument("--factor", type=float, default=1.0)
    args = parser.parse_args()
    print(json.dumps(probe(args.instance, args.budget, args.factor)))
