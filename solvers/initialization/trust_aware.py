"""Use graph-only trust during initialization of the experimental planar Huber recipe."""

from core.features import anchor_spread
from core.trust import edge_scores, edge_trust, keep_mask
from graph.structure import component_labels
from initialization.baseline_initialization import from_x0
from initialization.hop_mds import hop_mds_start
from initialization.rubber_band import harmonic_start, spread


def _connected_mask(param, budget, scores):
    """Return a mask that preserves the original graph's components, or None."""
    if scores is None:
        scores = edge_scores(param)
    if budget.expired():
        return None
    keep = keep_mask(param, scores) > 0
    if budget.expired() or not keep.any():
        return None
    if keep.all():
        return keep

    # A subgraph can only split components. The labels are consecutive from zero.
    last_label = component_labels(param.n, param.edges, keep).max()
    if budget.expired():
        return None
    if last_label > 0 and last_label != component_labels(param.n, param.edges).max():
        return None
    return keep


def trust_aware_start(model, budget, *, fallback, spread_min, scores=None, trust=None):
    """Use graph scores or weights supplied by the caller under the upstream deadline."""
    param = model.param

    def deadline_fallback():
        budget.initialization_method = "deadline-fallback"
        return from_x0(param)

    budget.initialization_method = "trust-analysis"
    if budget.expired():
        return deadline_fallback()
    collinear = anchor_spread(param) <= spread_min
    if budget.expired():
        return deadline_fallback()

    if collinear:
        keep = _connected_mask(param, budget, scores)
        if budget.expired():
            return deadline_fallback()
        if keep is None:
            budget.initialization_method = "unmasked-hop-mds"
            return fallback(model, budget)
        budget.initialization_method = "masked-hop-mds"
        return hop_mds_start(param, edge_mask=keep, deadline=budget.deadline)

    if trust is None:
        trust = edge_trust(param)
    if budget.expired():
        return deadline_fallback()
    budget.initialization_method = "weighted-harmonic-spread"
    return spread(param, harmonic_start(param, weights=trust, budget=budget), budget)
