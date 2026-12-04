"""Edge trust from the outlier ensemble, in the shapes the GNC pipeline takes as input.

The GNC pipeline (branch feature/localization-solver) has these seams, and each function here
feeds one of them without editing that pipeline's files:

    edge_trust      -> rubber_band.harmonic_start(weights=trust)   spring strength per edge
    keep_mask       -> hop_mds_start(edge_mask=keep), harmonic_start(edge_mask=keep)
    trusted_rule    -> any weight rule r -> w (core/weights.py there): w = trust * rule(r)
    fading_local    -> gnc(..., local=fading_local(weighted_lm, trust, rounds))
    suspect_share   -> a data-only feature next to core/features.anchor_spread there

Trust only guides the solve toward a good basin. The graded polish must use the official loss with
no trust: the grader scores the unweighted objective (docs/trust-recycle.md).
"""

import numpy as np

from outliers.context import EdgeContext
from outliers.ensemble import score_edges


GRAPH_DETECTORS = ("triangle_violation", "triangle_blame", "beyond_range")   # need no positions
POSITION_DETECTORS = GRAPH_DETECTORS + ("large_residual",)                    # also use residuals at x
WEIGHT_FLOOR = 0.05
WEIGHT_POWER = 2.0       # w = floor + (1 - floor) * (1 - score) ** power
SUSPECT_FROM = 0.7
MIN_DEGREE = 3


def edge_scores(param, x=None, *, names=None, context=None):
    """Combined ensemble score per edge in [0, 1] (1 = likely wrong).

    Default detectors: GRAPH_DETECTORS without positions, POSITION_DETECTORS with them. Pass a
    `context` (EdgeContext of param) to reuse its triangles across calls.
    """
    if context is None:
        context = EdgeContext(param)
    if x is not None:
        context = context.at(x)
    names = (GRAPH_DETECTORS if x is None else POSITION_DETECTORS) if names is None else names
    return score_edges(context, list(names)).combined


def edge_trust(param, x=None, *, names=None, floor=WEIGHT_FLOOR, power=WEIGHT_POWER, context=None):
    """Trust weight per edge in [floor, 1]: floor + (1 - floor) * (1 - score) ** power."""
    scores = edge_scores(param, x, names=names, context=context)
    return trust_from_scores(scores, floor=floor, power=power)


def trust_from_scores(scores, *, floor=WEIGHT_FLOOR, power=WEIGHT_POWER):
    """Map an existing ensemble score to edge weights."""
    return floor + (1.0 - floor) * (1.0 - scores) ** power


def keep_mask(param, scores, suspect_from=SUSPECT_FROM, min_degree=MIN_DEGREE):
    """1.0 for kept edges, 0.0 for removed ones, with at least min_degree kept per free sensor.

    An edge is removed when its score is >= suspect_from. The guard then puts back each free
    sensor's least suspect edges until it has min_degree, so no sensor is left free to drift.
    As a boolean mask (`keep > 0`) it fits hop_mds_start(edge_mask=) and harmonic_start(edge_mask=).
    """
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


def suspect_share(param, suspect_from=SUSPECT_FROM, *, context=None):
    """Share of edges the graph detectors call suspect: about 0 on A, 0.15-0.2 on B-D.

    Near 0 means there is nothing to distrust, so a solver should skip trust (on A the weighted
    cycles cost about 1%, experiment 04).
    """
    return float(np.mean(edge_scores(param, context=context) >= suspect_from))


def squared_rule():
    """Weight rule of the squared loss (every w = 1). Same as w_squared() in the GNC pipeline."""
    return lambda r: np.ones_like(r)


def graded_rule(param):
    """IRLS weight rule of the official loss. Same as w_for_loss(param.loss, param.delta) there."""
    if param.loss != "huber":
        return squared_rule()
    delta = param.delta
    return lambda r: np.minimum(1.0, delta / np.maximum(np.abs(r), 1e-300))


def trusted_rule(base_rule, trust):
    """The weight rule r -> trust * base_rule(r): a suspect edge pulls less under any loss."""
    trust = np.asarray(trust, dtype=float)
    return lambda r: trust * base_rule(r)


def fading_local(local, trust, rounds):
    """Wrap a local solver so that its first `rounds` calls lean on trust, and later calls don't.

    Call k (0-based) uses the rule r -> trust ** alpha_k * rule(r), alpha_k = max(0, 1 - k / rounds).
    GNC calls `local` once per mu, from large mu (almost the squared loss, where wrong edges pull
    hardest) down to mu = 1, so the trust prior fades out and the last rounds run the unmodified
    rule. `local` has the signature local(model, x, rule, budget, **options).
    """
    trust = np.asarray(trust, dtype=float)
    calls = [0]

    def wrapped(model, x, rule, budget, **options):
        alpha = max(0.0, 1.0 - calls[0] / max(rounds, 1))
        calls[0] += 1
        if alpha > 0:
            factor = trust ** alpha
            rule = (lambda base: (lambda r: factor * base(r)))(rule)
        return local(model, x, rule, budget, **options)

    return wrapped
