"""Starts in the GNC pipeline's protocol, start(model, budget) -> x, built on edge trust.

The GNC pipeline (branch feature/localization-solver) calls `initialize(model, budget)` and offers
the result (core/pipeline.run_steps there). Every start here always returns a finite projected
n x q array (the course x0 when time runs out), as that pipeline expects.

    trusted_mds_init   MDS with shortest paths over lengths d / trust (initialization/trusted_mds.py);
                       beat baseline MDS + LM on 17 of 18 B-D runs (docs/trust-recycle.md)
    trust_inputs       (trust, keep) for that pipeline's own starts, which already accept them:
                       harmonic_start(weights=trust), hop_mds_start(edge_mask=keep)
    best_of_starts     try several starts, each with a short warm-up, continue from the best;
                       guards against one start landing in a bad basin (C_1 at 5 s)
"""

import numpy as np

from problem import project
from core.trust import edge_scores, edge_trust, keep_mask
from initialization.baseline_initialization import from_x0
from initialization.trusted_mds import trusted_mds_start


BEST_OF_SHARE = 0.5      # share of the time left that best_of_starts may spend on all its starts


def trust_inputs(param, context=None):
    """(trust weights in [0.05, 1], boolean keep mask) from the graph detectors, no positions."""
    trust = edge_trust(param, context=context)
    keep = keep_mask(param, edge_scores(param, context=context)) > 0
    return trust, keep


def trusted_mds_init(model, budget, *, trust=None):
    """Trusted MDS within budget.deadline; x0 if its time estimate does not fit."""
    param = model.param
    trust = edge_trust(param) if trust is None else trust
    x = trusted_mds_start(param, trust, deadline=budget.deadline)
    return from_x0(param) if x is None else x


def best_of_starts(starts, warmup=None, share=BEST_OF_SHARE):
    """A start that runs every (name, start) in `starts` and returns the best by the official objective.

    Each start gets an equal slice of `share` of the time left, then `warmup(model, x, budget)`
    (e.g. refinement/steps.trusted_warmup) in what is left of its slice. Every result is offered
    to the budget, so the pipeline keeps the best point even if a later step does worse.
    """
    def initialize(model, budget):
        param = model.param
        total = budget.share(share)
        best_x, best_f = None, np.inf
        for index, (name, start) in enumerate(starts):
            if total.expired():
                break
            sub = total.share(1.0 / (len(starts) - index))
            x = start(model, sub)
            if warmup is not None and not sub.expired():
                x = warmup(model, x, sub)
            value = sub.offer(x, f"start {name}")
            if value is not None and value < best_f:
                best_x, best_f = x, value
        return project(param.x0, param) if best_x is None else project(best_x, param)

    return initialize
