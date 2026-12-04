"""Shared inputs for outlier detectors, computed once and reused by every detector.

A detector receives an EdgeContext and reads what it needs. Expensive pieces (triangles, degrees)
are computed on first use and cached, so ten detectors that use triangles enumerate them once.
Detectors must not modify the context or anything in it.
"""

from functools import cached_property

import numpy as np

from graph.structure import degrees
from graph.triangles import triangle_scores


class EdgeContext:
    """One instance's measurement graph, plus optional positions from a solver.

    Attributes: param, n, q, edges (m, 2), dist (m,), m, anchor, x (n, q) or None.
    """

    def __init__(self, param, x=None, tolerance=0.0):
        self.param = param
        self.n, self.q = param.n, param.q
        self.edges, self.dist = param.edges, param.dist
        self.m = len(param.edges)
        self.anchor = param.anchor
        self.tolerance = tolerance
        self.x = None if x is None else np.asarray(x, dtype=float)

    def at(self, x):
        """A context for positions x that reuses this one's cached triangles and degrees.

        Re-scoring after every solver stage then enumerates the triangles only once.
        """
        other = EdgeContext(self.param, x=x, tolerance=self.tolerance)
        for name in ("triangles", "degrees"):
            if name in self.__dict__:
                other.__dict__[name] = self.__dict__[name]
        return other

    @cached_property
    def triangles(self):
        """TriangleScores of the measured distances (graph/triangles.py)."""
        return triangle_scores(self.n, self.edges, self.dist, self.tolerance)

    @cached_property
    def degrees(self):
        return degrees(self.n, self.edges)

    @cached_property
    def residuals(self):
        """r = ||x_i - x_j|| - d_ij at the supplied positions, or None without positions."""
        return None if self.x is None else self.param.residuals(self.x)
