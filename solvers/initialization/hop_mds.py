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

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

from problem import project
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


def landmark_mds(distances, landmarks, q, seed=0):
    """Landmark MDS. distances: (k, n) distances from the k landmarks to every node -> n x q layout."""
    landmark_layout = classical_mds(distances[:, landmarks].copy(), q, seed)   # (k, q)
    squared = distances * distances
    mean = squared[:, landmarks].mean(axis=0)                                  # (k,)
    return (-0.5 * np.linalg.pinv(landmark_layout) @ (squared - mean[:, None])).T


def hop_mds_start(param, landmarks=LANDMARKS, seed=0, edge_mask=None):
    """Projected hop-count MDS layout. landmarks: number of landmark nodes (all anchors always are);
    None or >= n means full MDS. edge_mask: use only these edges."""
    graph = hop_graph(param, edge_mask)
    if landmarks is None or landmarks >= param.n:
        distances = fill_unreachable(shortest_path(graph, method="D", directed=False))
        layout = classical_mds(distances, param.q, seed)
    else:
        rng = np.random.default_rng(seed)
        sensors = np.setdiff1d(np.arange(param.n), param.anchor)
        chosen = np.concatenate([param.anchor, rng.choice(sensors, landmarks - len(param.anchor), replace=False)])
        distances = fill_unreachable(shortest_path(graph, method="D", directed=False, indices=chosen))
        layout = landmark_mds(distances, chosen, param.q, seed)
    return project(align_to_anchors(layout, param), param)
