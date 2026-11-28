"""Network features that predict which start works, computed from the data only (never the instance name),
so that decisions carry over to the hidden instances.

anchor_spread  second / first singular value of the centered anchor positions. Near 0 means collinear
               anchors: a layout and its mirror image fit them equally well. Public instances:
               B 0.004-0.009; all others >= 0.76. gnc_v5 uses it to choose its start.
anchor_detour  max / median over anchor pairs of (hop-count path length x median edge length) /
               straight-line distance. Around a hole or a bend, the graph path between anchors on
               opposite sides is much longer than the straight line. Public instances: C 1.96-3.09;
               A, B, D at most 1.30. Not used by gnc_v5 (gnc_v4 in the standalone project used it).
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path


def anchor_spread(param):
    singular = np.linalg.svd(param.anchor_pos - param.anchor_pos.mean(axis=0), compute_uv=False)
    return float(singular[1] / singular[0]) if len(singular) > 1 and singular[0] > 0 else 0.0


def anchor_detour(param):
    anchors = param.anchor_pos
    first, second = param.edges.T
    graph = sp.coo_matrix((np.ones(len(first)), (first, second)), shape=(param.n, param.n)).tocsr()
    hops = shortest_path(graph.maximum(graph.T), unweighted=True, directed=False, indices=param.anchor)
    path = hops[:, param.anchor] * np.median(param.dist)
    straight = np.linalg.norm(anchors[:, None] - anchors[None], axis=2)
    upper = np.triu_indices(len(anchors), 1)
    ok = np.isfinite(path[upper]) & (straight[upper] > 0)
    ratio = path[upper][ok] / straight[upper][ok]
    return float(ratio.max() / np.median(ratio)) if len(ratio) else 1.0
