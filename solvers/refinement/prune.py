"""Refinement by removing suspect edges during the optimization (hard removal, not weights).

    keep = edges the ensemble does not call suspect (score < SUSPECT_FROM), plus a guard
    repeat ROUNDS times:
        x = LM from x on the kept edges only              suspect edges have no pull at all
        keep = re-score with residuals at x, prune again  edges can come back once they fit
    x = LM on the official objective from x             the polish the grader scores

The guard keeps at least MIN_DEGREE edges per free sensor (its least suspect ones), so a pruned
sensor is never left free to drift. ROUNDS = 1 with no re-scoring is "prune once".
Returns every stage's output so the caller can keep the best one by the official objective.
"""

from time import perf_counter

import numpy as np

from outliers.context import EdgeContext
from outliers.ensemble import score_edges
from optimizers.weighted_lm import new_state, run_weighted_lm
from refinement.recycle import GRAPH_DETECTORS, RECYCLE_DETECTORS


SUSPECT_FROM = 0.7
MIN_DEGREE = 3
ROUNDS = 3
PRUNE_SHARE = 0.6        # share of the remaining time for the pruned rounds; the rest polishes


def keep_mask(param, scores, suspect_from=SUSPECT_FROM, min_degree=MIN_DEGREE):
    """1.0 for kept edges, 0.0 for removed ones, with at least min_degree kept per free sensor."""
    keep = scores < suspect_from
    edges = np.asarray(param.edges)
    free = np.ones(param.n, dtype=bool)
    free[np.asarray(param.anchor)] = False
    order = np.argsort(np.concatenate([edges[:, 0], edges[:, 1]]), kind="stable")
    ends = np.concatenate([edges[:, 0], edges[:, 1]])[order]
    bounds = np.searchsorted(ends, np.arange(param.n + 1))
    for node in np.flatnonzero(free):
        incident = order[bounds[node]:bounds[node + 1]] % len(edges)
        missing = min(min_degree, len(incident)) - int(keep[incident].sum())
        if missing > 0:
            removed = incident[~keep[incident]]
            keep[removed[np.argsort(scores[removed])[:missing]]] = True
    return keep.astype(float)


def edge_scores(param, x=None):
    names = GRAPH_DETECTORS if x is None else RECYCLE_DETECTORS
    return score_edges(EdgeContext(param, x=x), names).combined


def prune_refine(param, x, deadline, *, rounds=ROUNDS, rescore=True, prune_share=PRUNE_SHARE,
                 record=None, time_offset=0.0):
    """Pruned LM rounds, then the official polish, from x until `deadline` (perf_counter time).

    Returns a list of (label, positions) for every stage, ending with the polished point.
    """
    state = new_state()
    stages = []
    started = perf_counter()
    keep = keep_mask(param, edge_scores(param))
    round_time = prune_share * max(0.0, deadline - perf_counter()) / max(rounds, 1)

    def call(x, seconds, w):
        offset = time_offset + perf_counter() - started
        return run_weighted_lm(param, seconds, x0=x, edge_weights=w, state=state, record=record,
                               iteration_offset=state["iterations"], time_offset=offset)

    for index in range(rounds):
        seconds = min(round_time, deadline - perf_counter())
        if seconds <= state["trial_time"]:
            break
        x = call(x, seconds, keep)
        stages.append((f"round {index + 1} ({int(keep.sum())} of {len(keep)} edges)", x))
        if perf_counter() >= deadline:
            return stages
        if rescore and index + 1 < rounds:
            keep = keep_mask(param, edge_scores(param, x))

    seconds = deadline - perf_counter()
    if seconds > state["trial_time"]:
        x = call(x, seconds, None)
        stages.append(("polish", x))
    return stages
