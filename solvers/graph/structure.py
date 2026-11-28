"""Combinatorial structure of the measurement graph: triangles, connectivity, reach from the anchors.

Everything here uses only the edge list (and the anchor indices), never positions or ground truth.
Functions take plain arrays so they work on any instance: `n` nodes, `edges` an (m, 2) integer array.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def adjacency(n, edges, keep=None):
    """Symmetric 0/1 adjacency matrix (CSR). `keep` is an optional boolean mask over the edges."""
    edges = np.asarray(edges)
    if keep is not None:
        edges = edges[keep]
    ones = np.ones(2 * len(edges))
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    matrix = sp.csr_matrix((ones, (rows, cols)), shape=(n, n))
    matrix.data[:] = 1.0                     # duplicate edges count once
    return matrix


def degrees(n, edges, keep=None):
    """Number of neighbors of every node."""
    return np.diff(adjacency(n, edges, keep).indptr)


def triangles(n, edges):
    """Every triangle of the graph as a (t, 3) array of edge ids.

    For nodes a < b < c the row is (edge ab, edge bc, edge ac). Each triangle appears once.
    Assumes no duplicate edges and no self-loops (true for every public instance).
    """
    edges = np.asarray(edges)
    m = len(edges)
    if m == 0:
        return np.zeros((0, 3), dtype=int)
    low, high = edges.min(axis=1), edges.max(axis=1)

    # Edge id lookup by the key low * n + high.
    keys = low.astype(np.int64) * n + high
    by_key = np.argsort(keys)
    sorted_keys = keys[by_key]

    # Edges grouped by their lower endpoint: the "upward" neighbors of each node.
    by_low = np.argsort(low, kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(low, minlength=n))])

    # For each edge ab, try every upward edge bc of b and look up whether ac exists.
    counts = start[high + 1] - start[high]
    ab = np.repeat(np.arange(m), counts)
    offset = np.arange(len(ab)) - np.repeat(np.cumsum(counts) - counts, counts)
    bc = by_low[start[high[ab]] + offset]
    wanted = low[ab].astype(np.int64) * n + high[bc]
    position = np.minimum(np.searchsorted(sorted_keys, wanted), m - 1)
    found = sorted_keys[position] == wanted
    ac = by_key[position[found]]
    return np.stack([ab[found], bc[found], ac], axis=1)


def component_labels(n, edges, keep=None):
    """Connected-component label of every node."""
    _, labels = connected_components(adjacency(n, edges, keep), directed=False)
    return labels


def anchor_hops(n, edges, anchors, keep=None):
    """Fewest edges from each node to any anchor (0 at anchors, -1 if no anchor is reachable)."""
    matrix = adjacency(n, edges, keep)
    hops = np.full(n, -1)
    hops[anchors] = 0
    frontier = np.zeros(n)
    frontier[anchors] = 1.0
    level = 0
    while frontier.any():
        level += 1
        new = (matrix @ frontier > 0) & (hops < 0)
        hops[new] = level
        frontier = new.astype(float)
    return hops


def trilateration_rounds(n, edges, seeds, q=2, keep=None):
    """Round in which each node joins a trilateration chain grown from `seeds` (-1 if never).

    Seeds (anchors, or the three nodes of a triangle) are round 0. A node joins in the next round
    once it has at least q + 1 neighbors that have already joined, so its position relative to
    them is pinned down by distances alone. The number of rounds is how long the chain is, and
    errors accumulate along it. It ignores the geometry of those neighbors (collinear neighbors,
    such as type B's anchors on one line, still allow a mirror image), so it is an indicator, not
    a proof of unique position.
    """
    matrix = adjacency(n, edges, keep)
    rounds = np.full(n, -1)
    rounds[seeds] = 0
    placed = rounds >= 0
    step = 0
    while True:
        step += 1
        new = ~placed & (matrix @ placed.astype(float) >= q + 1)
        if not new.any():
            return rounds
        rounds[new] = step
        placed |= new


def seed_triangle(n, edges, tri, keep=None):
    """Nodes of a well-connected triangle to grow a trilateration chain from.

    Among triangles whose three edges are all kept, pick the one with the largest total node
    degree (counted over kept edges). Returns three node ids, or None when no triangle qualifies.
    """
    edges = np.asarray(edges)
    keep = np.ones(len(edges), dtype=bool) if keep is None else np.asarray(keep)
    usable = tri[keep[tri].all(axis=1)]
    if len(usable) == 0:
        return None
    degree = degrees(n, edges, keep)
    # Edge ab gives nodes a and b; edge bc adds c.
    first, second = edges[usable[:, 0]], edges[usable[:, 1]]
    shared = (second[:, 0] == first[:, 0]) | (second[:, 0] == first[:, 1])
    third = np.where(shared, second[:, 1], second[:, 0])
    nodes = np.column_stack([first, third])
    best = np.argmax(degree[nodes].sum(axis=1))
    return nodes[best]
