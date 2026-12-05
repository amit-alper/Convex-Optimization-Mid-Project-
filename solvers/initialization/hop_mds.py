"""Hop-count MDS-MAP: MDS-MAP [Shang03] on hop counts instead of measured distances, with landmarks.

Classical MDS on measured shortest paths (initialization/mds.py) is shrunk by wrong distances that are
too short: they become shortcuts. Here every edge has the same length, median(d), so shortest paths are
hop counts times a typical edge length, and a wrong measured value cannot distort them [Shang03, Sec. 2.2
step 1, the connectivity-only case].

For large n, landmark MDS (de Silva & Tenenbaum 2003; not in papers/) keeps the cost down: shortest paths
only from k landmark nodes (all anchors plus random sensors), classical MDS of the landmarks, then every
node is placed by triangulation from its distances to the landmarks. The anchor fit is the same as in
initialization/mds.py (align_to_anchors), as is the landmark MDS (classical_mds).
"""

from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

from problem import project
from initialization.baseline_initialization import from_x0
from initialization.mds import align_to_anchors, classical_mds


LANDMARKS = 400


def hop_graph(param, edge_mask=None):
    """Graph of the measured edges (only those with edge_mask True, if given), each of length median(d)."""
    keep = np.ones(len(param.dist), dtype=bool) if edge_mask is None else np.asarray(edge_mask, dtype=bool)
    first, second = param.edges[keep].T
    lengths = np.full(keep.sum(), np.median(param.dist[keep]))
    graph = sp.coo_matrix((lengths, (first, second)), shape=(param.n, param.n)).tocsr()
    return graph.maximum(graph.T)


def fill_unreachable(distances):
    """Disconnected pairs: treat them as the farthest reachable pair."""
    distances[~np.isfinite(distances)] = np.nanmax(distances[np.isfinite(distances)])
    return distances


def landmark_mds(distances, landmarks, q, seed=0, *, expired=None):
    """Landmark MDS. distances: (k, n) distances from the k landmarks to every node -> n x q layout."""
    landmark_layout = classical_mds(distances[:, landmarks].copy(), q, seed)   # (k, q)
    if expired is not None and expired():
        return None
    squared = distances * distances
    mean = squared[:, landmarks].mean(axis=0)                                  # (k,)
    if expired is not None and expired():
        return None
    inverse = np.linalg.pinv(landmark_layout)
    if expired is not None and expired():
        return None
    return (-0.5 * inverse @ (squared - mean[:, None])).T


def hop_mds_start(param, landmarks=LANDMARKS, seed=0, edge_mask=None, *, deadline=None):
    """Projected hop-count MDS layout, falling back to the course start if time expires.

    Use all anchors and sampled landmarks, or full MDS when landmarks is None or at least n.
    Optionally restrict the graph to the edges selected by edge_mask.
    """
    def expired():
        return deadline is not None and perf_counter() >= deadline

    if expired():
        return from_x0(param)
    graph = hop_graph(param, edge_mask)
    if expired():
        return from_x0(param)
    chosen = None
    if landmarks is not None and landmarks < param.n:
        rng = np.random.default_rng(seed)
        sensors = np.setdiff1d(np.arange(param.n), param.anchor)
        chosen = np.concatenate([param.anchor, rng.choice(sensors, landmarks - len(param.anchor), replace=False)])
    if expired():
        return from_x0(param)
    distances = shortest_path(graph, method="D", directed=False, indices=chosen)
    if expired():
        return from_x0(param)
    distances = fill_unreachable(distances)
    if expired():
        return from_x0(param)
    if chosen is None:
        layout = classical_mds(distances, param.q, seed)
    else:
        layout = landmark_mds(distances, chosen, param.q, seed, expired=expired)
    if layout is None or expired():
        return from_x0(param)
    positions = align_to_anchors(layout, param)
    return from_x0(param) if expired() else project(positions, param)
