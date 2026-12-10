"""Shared pieces of experiment 05: solver variants, seeded starts, and lifting until it stalls.

Nothing here changes a graded solver. Every variant wraps the reviewed combined solver
(solvers/gnc_v5_lbfgsb_combined_lifting.py) through its `wrap_recipe` hook and replaces at most
the start and the warm-up step:

    reviewed        the reviewed start and squared warm-up (seed 0 = the reviewed solver exactly)
    trusted_warmup  squared warm-up weighted by graph trust (refinement/steps.trusted_warmup)
    trust_start     trust-aware start: masked hop-count MDS (collinear anchors) or a
                    trust-weighted rubber band, then the reviewed warm-up
    huber_warmup    warm-up on the official Huber weights instead of the squared loss

`seed` varies the random choices inside the starts (hop-MDS landmarks, spread pair sampling),
so the same variant can land in different basins.

`lift_until_stall` is the extended-time escape: it repeats the reviewed lift from the current
best point, with a longer cap after each failure, until `patience` lifts in a row fail.
"""

import sys
from functools import partial
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT / "course_package", ROOT / "solvers", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402

import gnc_v5  # noqa: E402
import gnc_v5_lbfgsb_combined_lifting as combined  # noqa: E402
import gnc_v5_lbfgsb_lifting as integrated  # noqa: E402
import problem  # noqa: E402
from core.budget import Budget  # noqa: E402
from core.derivatives import Model  # noqa: E402
from core.features import anchor_spread  # noqa: E402
from core.trust import edge_trust  # noqa: E402
from core.weights import w_huber  # noqa: E402
from initialization.baseline_initialization import mds_start  # noqa: E402
from initialization.hop_mds import hop_mds_start  # noqa: E402
from initialization.rubber_band import harmonic_start, spread  # noqa: E402
from initialization.trust_aware import _connected_mask  # noqa: E402
from optimizers.weighted_lm import weighted_lm  # noqa: E402
from refinement.steps import trusted_warmup  # noqa: E402

VARIANTS = ("reviewed", "trusted_warmup", "trust_start", "huber_warmup")
LIFT_CAPS_S = (10.0, 20.0, 40.0)    # cap of one lift attempt: the reviewed 10 s, longer after failures
PATIENCE = 3                         # stop after this many lifts in a row fail to improve
CFG = gnc_v5.CONFIG


def collinear(param):
    return anchor_spread(param) <= CFG["spread_min"]


def seeded_start(model, budget, seed=0):
    """gnc_v5.choose_start with a seed; seed 0 returns the reviewed start."""
    param = model.param
    if param.loss != "huber":
        return mds_start(param, deadline=budget.deadline)
    if not collinear(param):
        return spread(param, harmonic_start(param, budget=budget), budget, seed=seed)
    return hop_mds_start(param, seed=seed, deadline=budget.deadline)


def trust_start(model, budget, seed=0):
    """The archived trust-aware start (initialization/trust_aware.py) with a seed."""
    param = model.param
    if param.loss != "huber":
        return seeded_start(model, budget, seed)
    if collinear(param):
        keep = _connected_mask(param, budget)
        if keep is None:
            return seeded_start(model, budget, seed)
        return hop_mds_start(param, seed=seed, edge_mask=keep, deadline=budget.deadline)
    trust = edge_trust(param)
    return spread(param, harmonic_start(param, weights=trust, budget=budget), budget, seed=seed)


def warmup_step(variant, param):
    """The replacement warm-up step of a variant, or None to keep the reviewed one."""
    local = partial(weighted_lm, linear=CFG["linear"])
    iters = CFG["warmup_iters"]
    if variant == "trusted_warmup":
        def step(model, x, budget):
            return trusted_warmup(model, x, budget, local=local, trust=edge_trust(param), iters=iters, tag="warmup")
        return step
    if variant == "huber_warmup":
        return lambda model, x, budget: local(model, x, w_huber(param.delta), budget, max_iters=iters, tag="warmup")
    return None


def wrap(variant, seed=0):
    """A wrap_recipe for the reviewed solver, or None for the reviewed solver itself."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if variant == "reviewed" and seed == 0:
        return None

    def wrapper(build):
        def recipe(model, max_time):
            initialize, steps = build(model, max_time)
            if model.param.loss != "huber":
                return initialize, steps
            start = trust_start if variant == "trust_start" else seeded_start
            replacement = warmup_step(variant, model.param)
            if replacement is not None:
                steps = [(name, replacement if name.startswith("warmup") else step) for name, step in steps]
            return partial(start, seed=seed), steps
        return recipe

    return wrapper


def run_variant(param, variant, seed, max_time=20.0):
    """One call of the reviewed combined solver with a variant: (x, objective, seconds, lift statuses)."""
    started = perf_counter()
    x, budget = combined.run(param, max_time, wrap_recipe=wrap(variant, seed))
    seconds = perf_counter() - started
    return x, problem.objective(problem.project(x, param), param), seconds, lift_statuses(budget)


def lift_statuses(budget):
    report = getattr(budget, "lifting_report", None) or {}
    statuses = [report.get("status", "")]
    second = report.get("second_attempt")
    if second:
        statuses.append(second.get("status", ""))
    return "/".join(s for s in statuses if s)


def lift_until_stall(model, budget, report, *, polish=None, caps=LIFT_CAPS_S, patience=PATIENCE,
                     lift=integrated.finish_lifting):
    """Repeat the reviewed lift from the best point until `patience` attempts in a row fail.

    The cap starts at caps[0]; each failure moves to the next (longer) cap, and an improvement
    resets it, because a lift from the same point with the same cap repeats the same trajectory.
    report["attempts"] lists one dict per attempt.
    """
    attempts = report.setdefault("attempts", [])
    failures = 0
    while failures < patience and budget.remaining() >= integrated.MIN_REMAINING_S:
        cap = caps[min(failures, len(caps) - 1)]
        before = budget.best_f
        details = {}
        lift(model, budget, details, polish=polish, cap_s=cap, attempt=len(attempts) + 1)
        improved = budget.best_f < before
        attempts.append({"attempt": len(attempts) + 1, "cap_s": cap, "status": details.get("status", ""),
                         "improved": improved, "best": budget.best_f, "elapsed_s": budget.elapsed()})
        failures = 0 if improved else failures + 1
    report["status"] = "stalled" if failures >= patience else "out-of-time"


def run_depth(param, max_time, *, variant="reviewed", seed=0):
    """The reviewed upstream pipeline, then lifts until they stall or max_time runs out.

    Returns (x, budget, report); budget.log holds every offered point with its time.
    """
    report = {}
    x, budget = integrated.run(param, max_time, wrap_recipe=wrap(variant, seed),
                               lift_finish=lambda model, budget, report, polish=None:
                               lift_until_stall(model, budget, report, polish=polish))
    return x, budget, budget.lifting_report if budget is not None else report


def run_depth_from(param, x, max_time):
    """Lifts until they stall, starting from a given planar point (breadth, then depth)."""
    model = Model(param)
    x = problem.project(x, param)
    budget = Budget(model, max_time, incumbent=(x, model.objective(x)))
    report = {}
    lift_until_stall(model, budget, report)
    return budget.best_x, budget, report


def best_so_far(log, offset_s=0.0):
    """[(seconds, best objective)] from a Budget log, one point per improvement."""
    curve, best = [], np.inf
    for elapsed, _tag, value in log:
        if np.isfinite(value) and value < best:
            best = value
            curve.append((offset_s + elapsed, best))
    return curve
