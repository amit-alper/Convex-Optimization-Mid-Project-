"""Anchored "rubber band" (harmonic) start, and the spread step that undoes its shrinking.

Rubber band. Fix the anchors, connect every measured pair by a spring of equal strength, and let the
sensors settle: each sensor ends at the average of its neighbors' positions. That is the convex
quadratic problem
    minimize  sum_{(i,j) in E} ||x_i - x_j||^2   subject to  x_a = anchor positions,
solved by one sparse linear system L_ff x_f = -L_fa x_a (L the graph Laplacian). There are no local
minima and the measured distances are not used, so wrong distances cannot distort it. Every anchor pulls
on the whole network at once, so the overall shape follows the anchors (unlike MDS, which grows the
layout from shortest paths). It shrinks distances, so it is only a starting point.

Spread. The rubber band collapses whole regions into thin curves. Two kinds of information spread them
back out, in one weighted least-squares problem solved by a few iterations of optimizers/weighted_lm.py:
  - measured pairs: ||x_i - x_j|| should be about d_ij. A Huber weight with a small threshold makes each
    pair pull with bounded force, so wrong distances cannot dominate;
  - unmeasured pairs two hops apart: they were not measured, so they are probably farther apart than the
    radio range R. Pairs closer than R are pushed apart (one-sided, also with a bounded force); pairs
    farther apart are left alone (weight 0).
R is estimated as a high quantile of the measured distances (the largest distance that gets measured).

The rubber band puts some neighbors almost on top of each other. For a pair closer than MIN_LENGTH,
SpreadModel lets the Jacobian row shrink to ~0 instead of using a unit direction that only rounding
error defines. Using the true unit vector (core.derivatives.Model) made gnc_v5 0.3-0.4% worse on C and D
at 20 s (public instances, 6 jittered starts each).
"""

from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from problem import project
from core.budget import QuietBudget
from core.derivatives import Model
from initialization.baseline_initialization import from_x0
from optimizers.weighted_lm import weighted_lm


MIN_LENGTH = 1e-12


class SpreadModel(Model):
    """Model whose edge directions are (x_i - x_j) / max(||x_i - x_j||, MIN_LENGTH)."""

    def edge_terms(self, x):
        difference = self.incidence @ x
        length = np.linalg.norm(difference, axis=1)
        return length - self.param.dist, difference / np.maximum(length, MIN_LENGTH)[:, None]


def harmonic_start(param, edge_mask=None, weights=None, *, budget=None):
    """Projected rubber-band layout with optional spring weights, edge mask, and deadline."""
    quiet = QuietBudget(budget)
    if quiet.expired():
        return from_x0(param)
    keep = np.ones(len(param.dist), dtype=bool) if edge_mask is None else np.asarray(edge_mask, dtype=bool)
    strength = np.ones(keep.sum()) if weights is None else np.asarray(weights, float)[keep]
    first, second = param.edges[keep].T
    n, free, anchor = param.n, param.free, param.anchor
    springs = sp.coo_matrix((strength, (first, second)), shape=(n, n)).tocsr()
    springs = springs + springs.T
    laplacian = (sp.diags(np.asarray(springs.sum(axis=1)).ravel()) - springs).tocsr()
    l_ff = laplacian[free][:, free]
    rhs = -(laplacian[free][:, anchor] @ param.anchor_pos)
    l_ff = l_ff + sp.identity(len(free)) * 1e-10 * max(l_ff.diagonal().max(), 1.0)   # no path to an anchor
    system = l_ff.tocsc()
    if quiet.expired():
        return from_x0(param)
    lu = spla.splu(system)
    columns = []
    for k in range(param.q):
        if quiet.expired():
            return from_x0(param)
        columns.append(lu.solve(rhs[:, k]))
    if quiet.expired():
        return from_x0(param)
    x = np.empty((n, param.q))
    x[anchor] = param.anchor_pos
    x[free] = np.column_stack(columns)
    x[~np.all(np.isfinite(x), axis=1)] = 0.5
    return project(x, param)


def two_hop_pairs(param, per_node, seed, *, budget=None):
    """Unmeasured two-hop pairs (at most per_node per node), or None at the setup cutoff."""
    if budget is not None and budget.expired():
        return None
    n = param.n
    first, second = param.edges.T
    adjacency = sp.coo_matrix((np.ones(len(first)), (first, second)), shape=(n, n)).tocsr()
    adjacency = ((adjacency + adjacency.T) > 0).astype(np.int8)
    if budget is not None and budget.expired():
        return None
    two_hop = (adjacency @ adjacency).tocsr()
    if budget is not None and budget.expired():
        return None
    two_hop.setdiag(0)
    two_hop = two_hop - two_hop.multiply(adjacency)              # drop pairs that are measured
    two_hop.eliminate_zeros()
    two_hop = sp.triu(two_hop, 1).tocsr()
    if budget is not None and budget.expired():
        return None
    rng = np.random.default_rng(seed)
    rows, cols = [], []
    for k in range(n):
        if budget is not None and budget.expired():
            return None
        neighbors = two_hop.indices[two_hop.indptr[k]:two_hop.indptr[k + 1]]
        if len(neighbors) > per_node:
            neighbors = rng.choice(neighbors, per_node, replace=False)
            if budget is not None and budget.expired():
                return None
        rows.append(np.full(len(neighbors), k))
        cols.append(neighbors)
    if budget is not None and budget.expired():
        return None
    pair_first = np.concatenate(rows)
    if budget is not None and budget.expired():
        return None
    pair_second = np.concatenate(cols)
    if budget is not None and budget.expired():
        return None
    return pair_first, pair_second


def spread(param, x, budget=None, iters=30, per_node=8, r_quantile=0.9, strength=0.5, delta_mult=2.0, seed=0,
           linear="cg"):
    """Spread x (see the module docstring). budget: anything with expired() (default: no deadline);
    nothing is offered to it, since the auxiliary problem is not the graded objective."""
    quiet = QuietBudget(budget)
    if quiet.expired():
        return x
    pairs = two_hop_pairs(param, per_node, seed, budget=budget)
    if pairs is None or quiet.expired():
        return x
    pair_first, pair_second = pairs
    radio_range = float(np.quantile(param.dist, r_quantile))
    auxiliary = SimpleNamespace(
        n=param.n, q=param.q, anchor=param.anchor, anchor_pos=param.anchor_pos, free=param.free,
        edges=np.concatenate([param.edges, np.column_stack([pair_first, pair_second])]),
        dist=np.concatenate([param.dist, np.full(len(pair_first), radio_range)]),
        loss="huber", delta=param.delta, x0=param.x0,
    )
    measured, threshold = len(param.dist), delta_mult * param.delta

    def weights(r):
        w = np.minimum(1.0, threshold / np.maximum(np.abs(r), 1e-300))
        w[measured:] *= strength * (r[measured:] < 0)          # unmeasured pairs: push apart only if too close
        return w

    if quiet.expired():
        return x
    model = SpreadModel(auxiliary)
    if quiet.expired():
        return x
    return weighted_lm(model, x, weights, quiet, max_iters=iters, offer=False, linear=linear, tag="spread")


def spread_rubber_band_start(param, budget=None, **options):
    """The rubber band, then spread, with an optional budget for both stages."""
    return spread(param, harmonic_start(param, budget=budget), budget, **options)
