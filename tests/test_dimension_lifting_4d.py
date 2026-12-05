"""Checks for the two-height escape and the retained official planar solution."""

import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pipelines.paths import COURSE, SOLVERS

sys.path[:0] = [str(COURSE), str(SOLVERS)]
import gnc_v5_lbfgsb_lifting as integrated
import problem
from core.budget import Budget
from core.derivatives import Model
from experiments.dimension_lifting_4d import lift
from optimizers import dimension_lifting as height
from optimizers import height_recovery as recovery


def star(n=4, loss="huber"):
    # One compressed edge per free vertex gives distinct, negative grounded eigenvalues.
    x = np.column_stack((np.linspace(.1, .7, n), np.full(n, .3)))
    edges = np.column_stack((np.zeros(n - 1, dtype=int), np.arange(1, n)))
    targets = np.linalg.norm(x[1:] - x[0], axis=1) + .07
    return problem.Instance(
        dict(x0=x, edges=edges, dist=targets, anchor=np.array([0]), anchor_pos=x[:1]),
        dict(kind="test", n=n, q=2, delta=.1, loss=loss),
    )


class DimensionLifting4DTests(unittest.TestCase):
    def test_four_coordinate_gradient_bounds_and_anchors(self):
        for loss in ("squared", "huber"):
            with self.subTest(loss=loss):
                param = star(loss=loss)
                model = height.LiftedObjective(Model(param), dimensions=4)
                layout = np.column_stack((param.x0, np.zeros((param.n, 2))))
                layout[1:, 2:] = [[.06, -.04], [-.03, .15], [.22, .03]]
                layout[2, 0] = .3  # Include the linear Huber regime.
                v = model.vector(layout)
                value, gradient = model.value_gradient(layout)
                self.assertAlmostEqual(value, param.objective(layout), places=15)
                for i in range(len(v)):
                    offset = np.zeros_like(v)
                    offset[i] = 1e-6
                    numeric = (param.objective(model.positions(v + offset))
                               - param.objective(model.positions(v - offset))) / 2e-6
                    self.assertAlmostEqual(gradient[i], numeric, delta=2e-10)
                np.testing.assert_array_equal(model.positions(v), layout)
                for bound, expected in [(model.bounds.lb, [0, 0, -.25, -.25]),
                                        (model.bounds.ub, [1, 1, .25, .25])]:
                    np.testing.assert_array_equal(bound.reshape(-1, 4), np.tile(expected, (len(param.free), 1)))
                    np.testing.assert_array_equal(model.positions(bound)[param.anchor], layout[param.anchor])

    def test_embedding_preserves_reviewed_3d_value_and_gradient_even_at_coincidence(self):
        param = star()
        planar = Model(param)
        native = height.at_height(param.x0, param.free, [0., -.04, .08])
        native[1] = native[0]  # Positive-target cusp, using the reviewed zero direction.
        flat = np.column_stack((native, np.zeros(param.n)))
        v3, g3 = height.LiftedObjective(planar).value_gradient(native)
        v4, g4 = height.LiftedObjective(planar, dimensions=4).value_gradient(flat)
        self.assertEqual(v3, v4)
        np.testing.assert_allclose(g4.reshape(-1, 4)[:, :3], g3.reshape(-1, 3), rtol=1e-15)
        np.testing.assert_array_equal(g4.reshape(-1, 4)[:, 3], 0.)
        np.testing.assert_array_equal(g4[:4], 0.)

    def test_verified_modes_seed_two_axes_at_the_reviewed_perturbation_norm(self):
        param = star()
        x, start = param.x0, param.objective(param.x0)
        hessian = height.grounded_height_hessian(Model(param), x)
        modes, _ = height.smallest_modes(hessian, np.inf)
        height.verify_modes(param, x, start, hessian, modes, np.inf)
        pair = lift.independent_pair(modes)
        self.assertTrue(all(m.verified and m.finite_difference < 0 for m in pair))
        three, _ = height.seed_height(param, x, pair[0], start, np.inf)
        report = {}
        four, value = lift.seed_two_modes(param, x, pair, start, np.inf, report)
        self.assertEqual(report["joint_seed_halvings"], 0)
        self.assertLess(value, start)
        self.assertEqual(value, param.objective(four))
        np.testing.assert_array_equal(four[:, :2], x)
        np.testing.assert_array_equal(four[param.anchor, 2:], 0)
        expected = np.linalg.norm(three[:, 2]) / np.sqrt(2)
        np.testing.assert_allclose(np.linalg.norm(four[:, 2:], axis=0), [expected, expected])
        self.assertEqual(np.linalg.matrix_rank(four[:, 2:]), 2)

    def test_dependent_or_unverified_modes_cannot_supply_a_pair(self):
        a = np.array([1., 0., 0.])
        b = np.array([0., 1., 0.])
        modes = [height.Mode(-1., -1., 0., v, verified=ok) for v, ok in
                 [(b, False), (a, True), (-a, True)]]
        self.assertIsNone(lift.independent_pair(modes))

    def test_one_verified_mode_reports_unavailability_and_retains_planar_input(self):
        param = star(n=2)
        x = param.x0
        score = param.objective(x)
        model = Model(param)
        budget = Budget(model, 10., frac=1., incumbent=(x, score))
        report = {}
        integrated.finish_lifting(model, budget, report, prepare=lift.prepare_4d)
        self.assertEqual(report["verified_modes"], 1)
        self.assertIn("two independent verified negative modes unavailable", report["status"])
        self.assertNotIn("recovery", report)
        np.testing.assert_array_equal(budget.best_x, x)
        self.assertEqual(budget.best_f, score)

    def test_no_late_scores_or_non_descending_joint_seed(self):
        param = star()
        x, start = param.x0, param.objective(param.x0)
        pair = [height.Mode(-1, -1, 0, v, verified=True) for v in np.eye(3)[:2]]
        with patch.object(param, "objective", wraps=param.objective) as score:
            self.assertEqual(lift.seed_two_modes(param, x, pair, start, -np.inf, {}), (None, None))
            score.assert_not_called()
        original = param.objective
        for late in (False, True):
            with self.subTest(late=late):
                clock = Mock(return_value=0.)
                def score(positions):
                    if positions.shape[1] == 3:
                        return original(positions)
                    if late:
                        clock.return_value = 11.
                        return start / 2
                    return start
                with (patch.object(param, "objective", side_effect=score), patch.object(height, "perf_counter", clock),
                      patch.object(lift, "perf_counter", clock)):
                    report = {}
                    self.assertEqual(lift.seed_two_modes(param, x, pair, start, 10., report), (None, None))
                    self.assertIn("no on-time downhill joint seed", report["lift_stop"])

    def test_recovery_reduces_both_axes_together_and_offers_only_planar_improvements(self):
        param = star()
        planar = recovery.PlanarModel(param)
        x, start = param.x0, param.objective(param.x0)
        lifted = np.column_stack((x, np.array([[0., 0.], [.04, -.2], [-.12, .08], [.1, -.03]])))
        budget = Budget(planar, 10., frac=1., incumbent=(x, start))
        seen = []
        def observe(model, positions, bound, label, cutoff):
            def optimize(model, seed, score, deadline, *, height_limit):
                seen.append(seed)
                self.assertEqual(height_limit, bound)
                return seed, score, 0, "test"
            return recovery.positive_stage(model, positions, bound, label, cutoff, optimize=optimize)
        stages = recovery.recover_planar(planar, lifted, budget, budget.deadline, gradual=True,
                                         positive=observe, polish=lambda *_: None)
        np.testing.assert_allclose([s["height_bound"] for s in stages], [.1, .025, 0.])
        for seed, scale in zip(seen, (.5, .125)):
            np.testing.assert_allclose(seed[:, 2:], scale * lifted[:, 2:])
            np.testing.assert_array_equal(seed[:, :2], x)
        self.assertEqual(stages[-1]["objective"], start)
        np.testing.assert_array_equal(budget.best_x, x)
        self.assertEqual(param.violation(budget.best_x), 0.)
