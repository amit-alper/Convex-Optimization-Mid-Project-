"""Landmark trusted MDS: trusted MDS (initialization/trusted_mds.py) with shortest paths from k landmarks only.

trusted_mds needs all n x n shortest paths over lengths d / trust, and its time guard skips it above
about 2,000 nodes at 5 s (experiment 08 start scan). Here the paths run only from k landmarks (all
anchors plus random sensors), and every node is placed by landmark MDS, exactly as hop_mds_start does
with hop counts (initialization/hop_mds.py). Only the edge lengths differ: d / trust instead of median(d).

Built from existing pieces, no solver file changes:
    edge_trust (core/trust.py)                 trust weights from the graph detectors
    landmark_mds, fill_unreachable (hop_mds)   landmark MDS and disconnected pairs
    align_to_anchors (initialization/mds.py)   fit to the anchors
"""

from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

import problem
from core.trust import edge_trust
from initialization.baseline_initialization import from_x0
from initialization.hop_mds import LANDMARKS, fill_unreachable, landmark_mds
from initialization.mds import align_to_anchors, classical_mds


def trusted_graph(param, trust):
    """Graph of the measured edges with lengths d / trust (a suspect edge counts up to 20 times longer)."""
    lengths = param.dist / np.maximum(trust, 1e-6)
    first, second = param.edges.T
    graph = sp.coo_matrix((lengths, (first, second)), shape=(param.n, param.n)).tocsr()
    return graph.maximum(graph.T)


def choose_landmarks(param, landmarks, seed=0):
    """All anchors plus random sensors, landmarks in all (as hop_mds_start); None = every node."""
    if landmarks is None or landmarks >= param.n:
        return None
    rng = np.random.default_rng(seed)
    sensors = np.setdiff1d(np.arange(param.n), param.anchor)
    extra = max(0, landmarks - len(param.anchor))
    return np.concatenate([param.anchor, rng.choice(sensors, extra, replace=False)])


def landmark_trusted_mds(param, trust=None, landmarks=LANDMARKS, seed=0, *, deadline=None, timings=None):
    """Projected landmark trusted MDS layout; the course x0 if the deadline passes first.

    timings: optional dict, filled with the seconds of each stage (trust, paths, embed).
    """
    def expired():
        return deadline is not None and perf_counter() >= deadline

    clock = perf_counter()

    def lap(name):
        nonlocal clock
        if timings is not None:
            now = perf_counter()
            timings[name] = round(now - clock, 4)
            clock = now

    if trust is None:
        trust = edge_trust(param)
    lap("trust")
    if expired():
        return from_x0(param)
    chosen = choose_landmarks(param, landmarks, seed)
    distances = shortest_path(trusted_graph(param, trust), method="D", directed=False, indices=chosen)
    lap("paths")
    if expired():
        return from_x0(param)
    distances = fill_unreachable(distances)
    if chosen is None:
        layout = classical_mds(distances, param.q, seed)
    else:
        layout = landmark_mds(distances, chosen, param.q, seed, expired=expired)
    if layout is None or expired():
        return from_x0(param)
    x = problem.project(align_to_anchors(layout, param), param)
    lap("embed")
    return from_x0(param) if expired() else x
