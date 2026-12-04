"""Triangle-inequality checks on the measured distances.

In a triangle of measured edges with lengths a <= b <= c, exact distances satisfy c <= a + b.
The relative slack (a + b - c) / c is negative when the three measurements cannot all be right.
Noise alone can push a nearly flat triangle slightly below zero; a wrong distance usually breaks
many of the triangles it belongs to. So the per-edge score is the fraction of its triangles that
are violated, and an edge with a high fraction is a likely wrong measurement. No positions or
ground truth are used.
"""

from dataclasses import dataclass

import numpy as np

from graph.structure import triangles


@dataclass
class TriangleScores:
    triangles: np.ndarray        # (t, 3) edge ids of every triangle
    slack: np.ndarray            # (t,) relative slack (a + b - c) / c; negative = violated
    violated: np.ndarray         # (t,) bool, slack < -tolerance
    count: np.ndarray            # (m,) triangles containing each edge
    violated_count: np.ndarray   # (m,) violated triangles containing each edge
    fraction: np.ndarray         # (m,) violated_count / count; nan for an edge in no triangle

    def flagged(self, threshold=0.5):
        """Edges whose violated fraction is at least `threshold` (edges in no triangle are never flagged)."""
        return np.nan_to_num(self.fraction, nan=0.0) >= threshold


def relative_slack(dist, tri):
    """(a + b - c) / c for each triangle, with c its longest measured side (0 where c is 0)."""
    sides = np.sort(np.asarray(dist)[tri], axis=1)
    a, b, c = sides[:, 0], sides[:, 1], sides[:, 2]
    return np.divide(a + b - c, c, out=np.zeros_like(c), where=c > 0)


def triangle_scores(n, edges, dist, tolerance=0.0):
    """Score every triangle and every edge of the measurement graph.

    `tolerance` is the relative slack treated as noise: a triangle counts as violated only when
    (a + b - c) / c < -tolerance. The default 0 flags every strict violation.
    """
    m = len(edges)
    tri = triangles(n, edges)
    slack = relative_slack(dist, tri)
    violated = slack < -tolerance
    count = np.bincount(tri.ravel(), minlength=m)
    violated_count = np.bincount(tri[violated].ravel(), minlength=m)
    with np.errstate(invalid="ignore", divide="ignore"):
        fraction = np.where(count > 0, violated_count / np.maximum(count, 1), np.nan)
    return TriangleScores(tri, slack, violated, count, violated_count, fraction)
