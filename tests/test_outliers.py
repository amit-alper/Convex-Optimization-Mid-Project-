"""Check the outlier detectors, their ensemble, and the outlier report."""

import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from experiments.pipelines.paths import COURSE, ROOT, SOLVERS


sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
from outliers import registry
from outliers.context import EdgeContext
from outliers.ensemble import SUSPECT, TRUSTED, UNCERTAIN, combine, rank_agreement, score_edges
from outliers.length_detectors import beyond_range, estimate_range
from outliers.residual_detectors import large_residual
from outliers.triangle_detectors import triangle_blame, triangle_violation
from experiments.pipelines.outlier_report import report


def square_with_wrong_diagonal():
    """Unit square 0-1-2-3 with both diagonals; diagonal 0-2 (edge 4) is measured as 5."""
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float) * 0.5
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]])
    dist = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    dist[4] = 5.0
    arrays = {"x0": points.copy(), "anchor": np.array([0]), "anchor_pos": points[[0]], "edges": edges, "dist": dist}
    meta = {"n": 4, "q": 2, "kind": "A", "loss": "huber", "delta": 0.05}
    return problem.Instance(arrays, meta), points


def public(name):
    return problem.load(COURSE / "public" / name)


class DetectorContractTests(unittest.TestCase):
    def test_every_registered_detector_returns_scores_in_range_and_leaves_param_alone(self):
        for filename in ("A_1.npz", "D_1.npz"):
            param = public(filename)
            dist, edges = param.dist.copy(), param.edges.copy()
            for x in (None, param.x0):
                ctx = EdgeContext(param, x=x)
                for name, detector in registry.DETECTORS.items():
                    with self.subTest(filename=filename, detector=name, positions=x is not None):
                        scores = detector(ctx)
                        self.assertEqual(scores.shape, (len(param.edges),))
                        voted = scores[~np.isnan(scores)]
                        self.assertTrue(np.all((voted >= 0) & (voted <= 1)))
            np.testing.assert_array_equal(param.dist, dist)
            np.testing.assert_array_equal(param.edges, edges)

    def test_every_detector_has_a_default_weight(self):
        self.assertEqual(set(registry.DEFAULT_WEIGHTS), set(registry.DETECTORS))


class TriangleDetectorTests(unittest.TestCase):
    def test_blame_singles_out_the_wrong_edge_that_violation_cannot(self):
        param, _ = square_with_wrong_diagonal()
        ctx = EdgeContext(param)
        violation, blame = triangle_violation(ctx), triangle_blame(ctx)
        # Violation charges each side half (one of its two triangles holds the wrong diagonal);
        # the other diagonal (edge 5) never shares a triangle with it.
        np.testing.assert_allclose(violation[:4], 0.5)
        self.assertEqual(violation[4], 1.0)
        self.assertEqual(violation[5], 0.0)
        # Blame shifts the sides' share onto the diagonal.
        self.assertGreater(blame[4], 0.9)
        self.assertTrue(np.all(np.delete(blame, 4) < 0.1))

    def test_edges_in_no_triangle_abstain(self):
        edges = np.array([[0, 1], [1, 2], [0, 2], [2, 3]])
        arrays = {"x0": np.zeros((4, 2)), "anchor": np.array([0]), "anchor_pos": np.zeros((1, 2)),
                  "edges": edges, "dist": np.array([1.0, 1.0, 3.0, 1.0])}
        param = problem.Instance(arrays, {"n": 4, "q": 2, "kind": "A", "loss": "squared", "delta": 0.0})
        ctx = EdgeContext(param)
        self.assertTrue(np.isnan(triangle_violation(ctx)[3]))
        self.assertTrue(np.isnan(triangle_blame(ctx)[3]))


class LengthDetectorTests(unittest.TestCase):
    def test_range_is_the_longest_edge_without_wrong_distances(self):
        param = public("A_1.npz")
        self.assertAlmostEqual(estimate_range(param.dist), param.dist.max())
        self.assertTrue(np.all(np.isnan(beyond_range(EdgeContext(param)))))

    def test_range_on_noisy_instances_is_about_half_the_longest_measurement(self):
        # Wrong distances on B-D spread to about twice the radio range.
        for filename in ("B_1.npz", "C_1.npz", "D_1.npz"):
            with self.subTest(filename=filename):
                param = public(filename)
                ratio = param.dist.max() / estimate_range(param.dist)
                self.assertLess(abs(ratio - 2.0), 0.15)

    def test_scores_abstain_up_to_range_and_reach_one_beyond_margin(self):
        rng = np.random.default_rng(0)
        dist = np.concatenate([np.sqrt(rng.random(2000)), [1.02, 1.5, 1.9]])   # density ~ d up to 1
        ctx = type("Ctx", (), {"dist": dist})()
        radius = estimate_range(dist)
        self.assertLess(abs(radius - 1.0), 0.1)
        scores = beyond_range(ctx)
        self.assertTrue(np.all(np.isnan(scores[dist <= radius])))
        self.assertEqual(scores[-1], 1.0)
        self.assertEqual(scores[-2], 1.0)


class ResidualDetectorTests(unittest.TestCase):
    def test_abstains_without_positions_and_flags_the_wrong_edge_with_them(self):
        param, points = square_with_wrong_diagonal()
        self.assertTrue(np.all(np.isnan(large_residual(EdgeContext(param)))))
        scores = large_residual(EdgeContext(param, x=points))
        self.assertEqual(scores[4], 1.0)
        np.testing.assert_allclose(np.delete(scores, 4), 0.0, atol=1e-12)


class EnsembleTests(unittest.TestCase):
    def test_mean_ignores_abstentions_and_all_abstain_gives_half(self):
        table = np.array([[0.2, np.nan], [0.2, 1.0], [np.nan, np.nan]])
        np.testing.assert_allclose(combine(table, [1.0, 1.0]), [0.2, 0.6, 0.5])
        np.testing.assert_allclose(combine(table, [1.0, 3.0]), [0.2, 0.8, 0.5])
        np.testing.assert_allclose(combine(table, [1.0, 1.0], "max"), [0.2, 1.0, 0.5])
        with self.assertRaises(ValueError):
            combine(table, [1.0, 1.0], "median")

    def test_categories_and_weights(self):
        param, _ = square_with_wrong_diagonal()
        scores = score_edges(EdgeContext(param), ["triangle_blame"])
        self.assertEqual(scores.categories()[4], SUSPECT)
        self.assertTrue(np.all(np.delete(scores.categories(), 4) == TRUSTED))
        weights = scores.weights(floor=0.1)
        self.assertTrue(np.all((weights >= 0.1) & (weights <= 1)))
        self.assertEqual(int(np.argmin(weights)), 4)
        scores.combined = np.array([0.0, 0.29, 0.3, 0.69, 0.7, 1.0])
        self.assertEqual(scores.categories().tolist(), [TRUSTED, TRUSTED, UNCERTAIN, UNCERTAIN, SUSPECT, SUSPECT])
        np.testing.assert_allclose(scores.weights(floor=0.0), 1.0 - scores.combined)

    def test_a_new_detector_plugs_in_through_the_registry(self):
        def always_suspect(ctx):
            return np.ones(ctx.m)

        param, _ = square_with_wrong_diagonal()
        with patch.dict(registry.DETECTORS, {"always_suspect": always_suspect}):
            scores = score_edges(EdgeContext(param), ["always_suspect"])
        self.assertEqual(scores.names, ["always_suspect"])
        np.testing.assert_allclose(scores.combined, 1.0)

    def test_unknown_detector_and_wrong_shape_are_rejected(self):
        param, _ = square_with_wrong_diagonal()
        with self.assertRaises(KeyError):
            score_edges(EdgeContext(param), ["nope"])
        with patch.dict(registry.DETECTORS, {"short": lambda ctx: np.zeros(2)}):
            with self.assertRaises(ValueError):
                score_edges(EdgeContext(param), ["short"])

    def test_rank_agreement(self):
        a = np.array([0.1, 0.2, 0.3, 0.4, np.nan])
        self.assertAlmostEqual(rank_agreement(a, a), 1.0)
        self.assertAlmostEqual(rank_agreement(a, -a), -1.0)
        self.assertTrue(np.isnan(rank_agreement(a, np.full(5, np.nan))))

    def test_ensemble_catches_more_too_long_edges_than_triangles_alone(self):
        param = public("C_1.npz")
        scores = score_edges(EdgeContext(param))
        too_long = param.dist > estimate_range(param.dist)
        triangle_hits = np.mean(scores.column("triangle_violation")[too_long] >= 0.5)
        ensemble_hits = np.mean(scores.combined[too_long] >= 0.5)
        self.assertGreater(ensemble_hits, triangle_hits)


class ReportTests(unittest.TestCase):
    def test_report_lists_every_detector_and_the_ensemble(self):
        text = report([COURSE / "public" / "A_1.npz", COURSE / "public" / "B_1.npz"])
        for name in list(registry.DETECTORS) + ["ensemble"]:
            self.assertIn(f"| B_1 | {name} |", text)
        self.assertIn("## Ensemble categories", text)

    def test_report_with_a_solver_feeds_position_detectors(self):
        text = report([COURSE / "public" / "A_1.npz"], ["large_residual"], solver=SOLVERS / "solver.py", budget=1.0)
        self.assertIn("| A_1 | large_residual | 100.0% |", text)

    def test_cli_rejects_unknown_instance(self):
        completed = subprocess.run(
            [sys.executable, "-B", "-m", "experiments.pipelines.outlier_report", "--only", "Z_9.npz"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("unknown public instance", completed.stderr)


if __name__ == "__main__":
    unittest.main()
