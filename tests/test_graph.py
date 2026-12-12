"""Check the measurement-graph analysis in solvers/graph/ and the graph report."""

import subprocess
import sys
import unittest
from itertools import combinations

import numpy as np

from experiments.pipelines.paths import COURSE, ROOT, SOLVERS


sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
from graph.agreement import edge_losses, node_displacement, residual_outliers, residual_threshold
from graph.structure import (
    anchor_hops, component_labels, degrees, seed_triangle, triangles, trilateration_rounds,
)
from graph.triangles import relative_slack, triangle_scores
from experiments.pipelines.graph_report import report


def brute_force_triangles(n, edges):
    """Triangles as sorted node triples, by checking every triple."""
    present = {tuple(sorted(edge)) for edge in edges.tolist()}
    return {
        (a, b, c) for a, b, c in combinations(range(n), 3)
        if {(a, b), (b, c), (a, c)} <= present
    }


def as_node_triples(edges, tri):
    return {tuple(sorted(set(edges[row].ravel().tolist()))) for row in tri}


def make_instance(points, edges, anchors, loss="huber", delta=0.05, dist=None):
    points, edges = np.asarray(points, dtype=float), np.asarray(edges)
    if dist is None:
        dist = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    arrays = {
        "x0": points.copy(), "anchor": np.asarray(anchors), "anchor_pos": points[anchors],
        "edges": edges, "dist": np.asarray(dist, dtype=float),
    }
    return problem.Instance(arrays, {"n": len(points), "q": 2, "kind": "A", "loss": loss, "delta": delta})


class TriangleEnumerationTests(unittest.TestCase):
    def test_complete_graph_on_four_nodes_has_four_triangles(self):
        edges = np.array(list(combinations(range(4), 2)))
        tri = triangles(4, edges)
        self.assertEqual(len(tri), 4)
        self.assertEqual(as_node_triples(edges, tri), brute_force_triangles(4, edges))

    def test_rows_hold_three_distinct_edges_of_one_triangle(self):
        edges = np.array([[2, 0], [0, 1], [1, 2], [2, 3]])        # one triangle, unsorted endpoints
        tri = triangles(4, edges)
        self.assertEqual(len(tri), 1)
        self.assertEqual(sorted(tri[0].tolist()), [0, 1, 2])

    def test_matches_brute_force_on_random_graphs(self):
        rng = np.random.default_rng(3)
        for seed in range(5):
            with self.subTest(seed=seed):
                n = 25
                pairs = np.array(list(combinations(range(n), 2)))
                edges = pairs[rng.random(len(pairs)) < 0.3]
                edges = np.where(rng.random((len(edges), 1)) < 0.5, edges, edges[:, ::-1])
                tri = triangles(n, edges)
                self.assertEqual(len(tri), len(brute_force_triangles(n, edges)))
                self.assertEqual(as_node_triples(edges, tri), brute_force_triangles(n, edges))

    def test_graph_without_edges_has_no_triangles(self):
        self.assertEqual(triangles(3, np.zeros((0, 2), dtype=int)).shape, (0, 3))


class TriangleScoreTests(unittest.TestCase):
    def test_slack_sign_marks_violations(self):
        dist = np.array([1.0, 1.0, 1.5, 1.0, 1.0, 3.0])
        tri = np.array([[0, 1, 2], [3, 4, 5]])
        np.testing.assert_allclose(relative_slack(dist, tri), [0.5 / 1.5, -1.0 / 3.0])

    def test_wrong_distance_is_flagged_in_most_of_its_triangles(self):
        # Square 0-1-2-3 with both diagonals: every edge is in two triangles.
        points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]])
        dist = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
        dist[4] = 5.0                                              # diagonal 0-2 is wrong
        scores = triangle_scores(4, edges, dist)
        self.assertEqual(scores.count.tolist(), [2] * 6)
        self.assertEqual(scores.fraction[4], 1.0)
        # Each side shares one of its two triangles with the wrong diagonal, so it takes half the
        # blame. With so few triangles per edge only a stricter threshold isolates the wrong one.
        self.assertTrue(np.all(np.delete(scores.fraction, 4) <= 0.5))
        self.assertEqual(scores.flagged(0.75).tolist(), [False, False, False, False, True, False])

    def test_tolerance_ignores_small_violations_and_isolated_edges_get_nan(self):
        edges = np.array([[0, 1], [1, 2], [0, 2], [2, 3]])
        dist = np.array([1.0, 1.0, 2.02, 1.0])                     # 1% too long
        self.assertTrue(triangle_scores(4, edges, dist).violated.all())
        loose = triangle_scores(4, edges, dist, tolerance=0.02)
        self.assertFalse(loose.violated.any())
        self.assertTrue(np.isnan(loose.fraction[3]))
        self.assertFalse(loose.flagged(0.01)[3])

    def test_flagged_share_on_public_instances_is_close_to_the_wrong_distance_rate(self):
        # The handout states 0%, 30%, 30%, 40% wrong distances for types A-D.
        for filename, rate in (("A_1.npz", 0.0), ("B_1.npz", 0.3), ("C_1.npz", 0.3), ("D_1.npz", 0.4)):
            with self.subTest(filename=filename):
                param = problem.load(COURSE / "public" / filename)
                share = triangle_scores(param.n, param.edges, param.dist).flagged().mean()
                self.assertLess(abs(share - rate), 0.05)


class ConnectivityTests(unittest.TestCase):
    def setUp(self):
        # Path 0-1-2-3 plus an isolated node 4.
        self.edges = np.array([[0, 1], [1, 2], [2, 3]])

    def test_degrees_components_and_hops(self):
        self.assertEqual(degrees(5, self.edges).tolist(), [1, 2, 2, 1, 0])
        labels = component_labels(5, self.edges)
        self.assertEqual(len(set(labels.tolist())), 2)
        self.assertEqual(anchor_hops(5, self.edges, [0]).tolist(), [0, 1, 2, 3, -1])

    def test_keep_mask_removes_edges(self):
        keep = np.array([True, False, True])
        self.assertEqual(anchor_hops(5, self.edges, [0], keep).tolist(), [0, 1, -1, -1, -1])
        self.assertEqual(len(set(component_labels(5, self.edges, keep).tolist())), 3)

    def test_trilateration_needs_three_placed_neighbors(self):
        # Triangle 0-1-2 seeds; node 3 sees all three; node 4 sees only 2 and 3; node 5 sees 2, 3, 4.
        edges = np.array([[0, 1], [1, 2], [0, 2], [3, 0], [3, 1], [3, 2], [4, 2], [4, 3], [5, 2], [5, 3], [5, 4]])
        rounds = trilateration_rounds(6, edges, [0, 1, 2])
        self.assertEqual(rounds.tolist(), [0, 0, 0, 1, -1, -1])

    def test_seed_triangle_prefers_high_degree_kept_triangles(self):
        edges = np.array([[0, 1], [1, 2], [0, 2], [2, 3], [3, 4], [2, 4], [4, 5], [2, 5], [3, 5]])
        tri = triangles(6, edges)
        self.assertEqual(sorted(seed_triangle(6, edges, tri).tolist()), [2, 3, 4])
        nothing = np.zeros(len(edges), dtype=bool)
        self.assertIsNone(seed_triangle(6, edges, tri, nothing))


class AgreementTests(unittest.TestCase):
    def test_displacement_outliers_and_losses(self):
        points = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
        edges = np.array([[0, 1], [1, 2], [0, 2]])
        dist = np.array([1.0, np.sqrt(2), 1.5])                    # edge 0-2 off by 0.5
        param = make_instance(points, edges, [0], dist=dist)
        moved = points.copy()
        moved[2] += [0.3, 0.4]
        np.testing.assert_allclose(node_displacement(points, moved), [0, 0, 0.5])
        self.assertEqual(residual_outliers(param, points).tolist(), [False, False, True])
        losses = edge_losses(param, points)
        self.assertAlmostEqual(float(losses.mean()), param.objective(points))

    def test_squared_loss_threshold_uses_robust_spread(self):
        param = make_instance([[0, 0], [1, 0]], [[0, 1]], [0], loss="squared", delta=0.0)
        self.assertAlmostEqual(residual_threshold(param, np.array([-0.1, 0.1, 0.1])), 3 * 1.4826 * 0.1)


class ReportTests(unittest.TestCase):
    def test_report_without_solvers_lists_every_instance(self):
        text = report([COURSE / "public" / "A_1.npz", COURSE / "public" / "D_1.npz"])
        for heading in ("## Connectivity", "## Triangle inequality", "| A_1 |", "| D_1 |"):
            self.assertIn(heading, text)
        self.assertNotIn("## Solutions", text)

    def test_report_with_solvers_compares_their_solutions(self):
        solvers = [SOLVERS / "solver.py", SOLVERS / "baselines/pgd.py"]
        text = report([COURSE / "public" / "A_1.npz"], solvers, budget=1.0)
        self.assertIn("| A_1 | solver |", text)
        self.assertIn("| A_1 | solver vs pgd |", text)

    def test_cli_rejects_unknown_instance(self):
        completed = subprocess.run(
            [sys.executable, "-B", "-m", "experiments.pipelines.graph_report", "--only", "Z_9.npz"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("unknown public instance", completed.stderr)


if __name__ == "__main__":
    unittest.main()
