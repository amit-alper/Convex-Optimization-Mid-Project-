"""MDS-MAP whose shortest paths avoid suspect edges.

The baseline MDS (mds.py) runs shortest paths over every measured edge. A wrong distance that is
too short is a false shortcut: it pulls far-apart regions together in the whole layout. Here
each edge's path length is d / w, with w its trust weight in (0, 1] from the outlier ensemble,
so a suspect edge (w = 0.05) counts twenty times longer and paths route around it. The
eigendecomposition and anchor fit are the baseline's (mds.classical_mds, mds.align_to_anchors).
"""

from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

from problem import project
from initialization.mds import (
    EMBED_SECONDS_PER_PAIR, MIN_STAGE_TIME, PATH_SECONDS_PER_WORK_UNIT, align_to_anchors, classical_mds,
)


def trusted_path_distances(param, edge_weights):
    """n x n shortest-path distances with edge lengths d / w."""
    lengths = param.dist / np.maximum(edge_weights, 1e-6)
    first, second = param.edges.T
    graph = sp.csr_matrix((lengths, (first, second)), shape=(param.n, param.n))
    distances = shortest_path(graph, directed=False)
    finite = np.isfinite(distances)
    if not finite.all():
        distances[~finite] = distances[finite].max()
    return distances


def trusted_mds_start(param, edge_weights, seed=0, *, deadline=None):
    """Projected trusted MDS layout, or None if the deadline rules out a stage."""
    if deadline is not None:
        path_time = max(MIN_STAGE_TIME, PATH_SECONDS_PER_WORK_UNIT * param.n * (param.n + len(param.edges)))
        embed_time = max(MIN_STAGE_TIME, EMBED_SECONDS_PER_PAIR * param.n ** 2)
        if deadline - perf_counter() < path_time + embed_time:
            return None
    distances = trusted_path_distances(param, edge_weights)
    if deadline is not None and deadline - perf_counter() < embed_time:
        return None
    relative = classical_mds(distances, param.q, seed)
    positions = align_to_anchors(relative, param)
    if deadline is not None and perf_counter() >= deadline:
        return None
    return project(positions, param)
