"""Use graph trust to propose height seeds for the original lifting objective."""

from dataclasses import replace
from functools import partial
from time import perf_counter

import numpy as np

from core.trust import edge_trust

from .dimension_lifting import (
    DeadlineReached, at_height, grounded_height_hessian, prepare_lift, score_before,
    seed_peak, smallest_modes, unit_peak_direction, verify_modes,
)


def trust_modes(model, x, start_score, original, deadline, report):
    """Return trust proposals with Rayleigh quotients and probes on the original objective."""
    started = perf_counter()
    report.update(trust_stop="curvature deadline", trust_candidates=0, trust_verified_modes=0)
    if started >= deadline:
        return []

    try:
        weights = edge_trust(model.param)
    finally:
        report["trust_s"] = perf_counter() - started
    if perf_counter() >= deadline:
        return []
    weighted = grounded_height_hessian(model, x, edge_weights=weights)
    if perf_counter() >= deadline:
        return []
    candidates, stop = smallest_modes(weighted, deadline)

    modes = []
    for candidate in candidates:
        if perf_counter() >= deadline:
            break
        v = candidate.vector
        rayleigh = float((v @ (original.matrix @ v)) / (v @ v))
        if perf_counter() >= deadline:
            break
        modes.append(replace(candidate, rayleigh=rayleigh))
    verify_modes(model.param, x, start_score, original, modes, deadline)
    report.update(trust_stop=stop if perf_counter() < deadline else "curvature deadline",
                  trust_candidates=len(modes), trust_verified_modes=sum(mode.verified for mode in modes))
    return modes


def score_seed_at_peak(param, x, mode, peak, deadline):
    """Score a signed, unit-peak direction at a common absolute height."""
    if perf_counter() >= deadline:
        return None
    seed = at_height(x, param.free, peak * unit_peak_direction(mode.vector))
    scored = score_before(param.objective, seed, deadline)
    return (seed, scored[0]) if scored is not None else None


def _best_seed_at_peak(param, x, modes, peak, deadline, ceiling):
    best = None
    for mode in modes:
        if not mode.verified:
            continue
        scored = score_seed_at_peak(param, x, mode, peak, deadline)
        if scored is None:
            raise DeadlineReached
        seed, value = scored
        if np.isfinite(value) and value < ceiling:
            best = seed, value
            ceiling = value
    return best


def propose_trust_seed(model, x, start_score, hessian, modes, deadline, report):
    """Use a trust seed only if it beats the incumbent and original seeds at the same peak."""
    started = perf_counter()
    try:
        trusted = trust_modes(model, x, start_score, hessian, deadline, report)
        if not any(mode.verified for mode in trusted):
            report["trust_seed_stop"] = "no verified trust mode"
            return None
        if perf_counter() >= deadline:
            raise DeadlineReached
        param = model.param
        peak = seed_peak(param)
        baseline = _best_seed_at_peak(param, x, modes, peak, deadline, start_score)
        score = start_score if baseline is None else baseline[1]
        proposal = _best_seed_at_peak(param, x, trusted, peak, deadline, score)
        report["trust_seed_stop"] = "selected" if proposal is not None else "no better finite seed"
        return proposal
    except DeadlineReached:
        report["trust_seed_stop"] = "curvature deadline"
        return None
    except Exception as error:
        report.update(trust_seed_stop="trust proposal error", trust_error=f"{type(error).__name__}: {error}")
        return None
    finally:
        report["trust_analysis_s"] = perf_counter() - started


prepare_trust_guided_lift = partial(prepare_lift, propose_seed=propose_trust_seed)
