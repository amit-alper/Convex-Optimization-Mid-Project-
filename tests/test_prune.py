"""Check edge pruning: the degree guard and the prune-and-refine stages."""

import sys
import unittest
from time import perf_counter

import numpy as np

from experiments.pipelines.paths import COURSE, SOLVERS


sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
from initialization.baseline_initialization import from_x0
from refinement.prune import MIN_DEGREE, edge_scores, keep_mask, prune_refine


def public(name):
    return problem.load(COURSE / "public" / name)


class KeepMaskTests(unittest.TestCase):
    def test_removes_suspect_edges_but_keeps_min_degree_per_free_sensor(self):
        param = public("B_1.npz")
        scores = edge_scores(param)
        keep = keep_mask(param, scores)
        self.assertTrue(set(np.unique(keep)) <= {0.0, 1.0})
        self.assertGreater((keep == 0).sum(), 0)
        self.assertTrue(np.all(keep[scores < 0.7] == 1.0))
        free = np.setdiff1d(np.arange(param.n), param.anchor)
        degree = np.bincount(param.edges[keep == 1].ravel(), minlength=param.n)
        full = np.bincount(param.edges.ravel(), minlength=param.n)
        self.assertTrue(np.all(degree[free] >= np.minimum(MIN_DEGREE, full[free])))

    def test_guard_restores_the_least_suspect_edges(self):
        param = public("A_1.npz")
        scores = np.ones(len(param.edges))      # every edge suspect
        keep = keep_mask(param, scores)
        self.assertGreater(keep.sum(), 0)


class PruneRefineTests(unittest.TestCase):
    def test_stages_end_with_polish_and_respect_the_deadline(self):
        param = public("B_1.npz")
        x = from_x0(param)
        deadline = perf_counter() + 1.5
        stages = prune_refine(param, x, deadline, rounds=2)
        self.assertLess(perf_counter(), deadline + 0.5)
        self.assertEqual(stages[-1][0], "polish")
        for _, positions in stages:
            np.testing.assert_allclose(positions, problem.project(positions, param))
        self.assertLess(problem.objective(stages[-1][1], param), problem.objective(x, param))


if __name__ == "__main__":
    unittest.main()
