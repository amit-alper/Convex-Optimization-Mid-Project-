"""Select height seeds from matched pools for the original lifting objective."""

from dataclasses import replace
from functools import partial
from time import perf_counter

import numpy as np

from core.trust import edge_trust

from .dimension_lifting import (
    MODE_COUNT, at_height, grounded_height_hessian, prepare_lift, score_before,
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


def propose_pool_seed(model, x, start_score, hessian, modes, deadline, report, *, include_trust=False):
    """Rank every verified candidate at one peak using the original lifted objective."""
    report.update(original_candidates=len(modes), trust_candidates=0, trust_verified_modes=0,
                  seed_evaluations=0, seed_selection_stop="curvature deadline")
    candidates = [("original", mode) for mode in modes]
    if include_trust:
        started = perf_counter()
        try:
            trusted = trust_modes(model, x, start_score, hessian, deadline, report)
            candidates.extend(("trust", mode) for mode in trusted)
        except Exception as error:
            report.update(trust_stop="trust proposal error", trust_error=f"{type(error).__name__}: {error}")
        finally:
            report["trust_analysis_s"] = perf_counter() - started

    if perf_counter() >= deadline:
        return None
    param = model.param
    peak = seed_peak(param)
    best = None
    ceiling = start_score
    for source, mode in candidates:
        if not mode.verified:
            continue
        scored = score_seed_at_peak(param, x, mode, peak, deadline)
        if scored is None:
            return None
        seed, value = scored
        report["seed_evaluations"] += 1
        if np.isfinite(value) and value < ceiling:
            best = seed, value, source
            ceiling = value
    report["seed_selection_stop"] = "selected" if best is not None else "no downhill finite seed"
    return best


prepare_six_unweighted_lift = partial(prepare_lift, mode_count=2 * MODE_COUNT, propose_seed=propose_pool_seed)
prepare_trust_guided_lift = partial(prepare_lift, propose_seed=partial(propose_pool_seed, include_trust=True))
