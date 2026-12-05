"""Principal-axis rotation, nested height bounds, common polishing clock and planar retention."""

import sys
import unittest
from unittest.mock import patch

import numpy as np

from pipelines.paths import COURSE, SOLVERS
sys.path[:0] = [str(COURSE), str(SOLVERS)]
import problem
from experiments.dimension_lifting_4d import sequential_recovery as seq
from experiments.dimension_lifting_4d.recovery_benchmark import PLAN, load_inputs, verify_states
from optimizers import dimension_lifting as lift


def example():
    x = np.array([[.12, .15], [.3, .25], [.6, .72], [.28, .8]])
    edges = np.array([[0, 1], [2, 0], [3, 0], [1, 2], [1, 3], [2, 3]])
    d = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
    param = problem.Instance(dict(x0=x, anchor=np.array([0]), anchor_pos=x[:1], edges=edges, dist=d),
                             dict(kind="test", n=len(x), q=2, loss="huber", delta=.1))
    p = np.column_stack((x, [[0., 0.], [.13, .06], [.04, -.02], [.03, .09]]))
    p[1, :2] += .03
    return param, x, p


class SequentialRecoveryTests(unittest.TestCase):
    def test_actual_archive_rotation_preserves_edge_lengths_and_scores(self):
        cases, _ = load_inputs()
        for name, (p, points, _, _) in cases.items():
            with self.subTest(instance=name):
                x = points[4]
                rotated, s, v = seq.rotate_heights(x, p.free)
                ii, jj = p.edges.T
                np.testing.assert_allclose(np.linalg.norm(rotated[ii]-rotated[jj], axis=1),
                                           np.linalg.norm(x[ii]-x[jj], axis=1), rtol=2e-14)
                np.testing.assert_array_equal(rotated[p.anchor], x[p.anchor])
                np.testing.assert_allclose(v.T @ v, np.eye(2), atol=1e-14)
                gram = rotated[:, 2:].T @ rotated[:, 2:]
                np.testing.assert_allclose(gram, np.diag(s*s), atol=1e-14)
                self.assertGreater(s[0], s[1])
                np.testing.assert_allclose(p.objective(rotated), p.objective(x), rtol=1e-14)

    def test_anisotropic_box_and_exact_weak_drop(self):
        p, _, x = example()
        model = seq.CountedModel(p)
        caps = [.25, .012]
        box = lift.LiftedObjective(model, dimensions=4, height_limit=caps).bounds
        np.testing.assert_array_equal(box.lb.reshape(-1,4)[0], [0,0,-.25,-.012])
        np.testing.assert_array_equal(box.ub.reshape(-1,4)[0], [1,1,.25,.012])
        def observe(m, seed, value, deadline, *, height_limit):
            return seed, value, 0, "test"
        new, _ = seq.weak_stage(model, x, caps[1], "weak-half", np.inf, observe)
        np.testing.assert_array_equal(new[:, :3], x[:, :3])
        self.assertLessEqual(np.abs(new[:,3]).max(), caps[1])
        three, report = seq.weak_stage(model, new, 0., "drop-to-3d", np.inf, observe)
        np.testing.assert_array_equal(three, new[:, :3])
        self.assertEqual(report["seed_objective"], p.objective(three))
        flat = x.copy()
        flat[:,3] = 0.
        still_four, _ = seq.weak_stage(model, flat, 0., "weak-half", np.inf, observe)
        np.testing.assert_array_equal(still_four, flat)

    def test_common_polish_cap_progression_counts_and_retention(self):
        p, x, four = example()
        for arm in seq.ARMS:
            with self.subTest(arm=arm):
                start = four[:,:3] if arm == "reference" else four
                r, states = seq.run_arm(p, start, x, p.objective(x), arm)
                verify_states(p, start, x, r, states)
                stages = r["stages"]
                expected = (["weak-half","weak-eighth","drop-to-3d"] if arm == "sequential" else [])
                self.assertEqual([s["stage"] for s in stages], expected+["h-half","h-eighth","zero"])
                self.assertAlmostEqual(stages[-2]["cutoff_s"], seq.LIFTED_SECONDS, places=7)
                self.assertAlmostEqual(stages[-1]["polish_alloc_s"], seq.POLISH_SECONDS, places=7)
                self.assertGreater(stages[-1]["polish_gradients"], 0)
                self.assertGreater(r["lifted_fused_evaluations"], 0)
                np.testing.assert_array_equal(states["retained"], x)
                self.assertEqual(r["final_objective"], 0.)

    def test_late_validation_cannot_replace_the_official_incumbent(self):
        p, x, four = example()
        poor = x.copy()
        poor[1:] = .5
        with patch.object(seq.lift, "score_before", return_value=None):
            r, states = seq.run_arm(p, four[:, :3], poor, p.objective(poor), "reference")
        self.assertEqual(r["validation"], "deadline")
        self.assertLess(r["stages"][-1]["objective"], p.objective(poor))
        np.testing.assert_array_equal(states["retained"], poor)

    def test_orders_balance_each_arm_across_instances(self):
        arms = [order for _, order in PLAN]
        for column in zip(*arms):
            self.assertCountEqual(column, seq.ARMS)
