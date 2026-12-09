"""Check the experiment 10 arm: the reviewed recipe minus its LM polish step."""

import sys
import unittest

from pipelines.paths import COURSE, SOLVERS


sys.path.insert(0, str(COURSE))
sys.path.insert(0, str(SOLVERS))
import problem
import gnc_v5_lbfgsb
import gnc_v5_lbfgsb_no_lm_polish as arm
from core.derivatives import Model


def load(name):
    return problem.load(COURSE / "public" / name)


class Recipe(unittest.TestCase):
    def steps(self, name, wrap=None):
        build = gnc_v5_lbfgsb.recipe if wrap is None else wrap(gnc_v5_lbfgsb.recipe)
        initialize, steps = build(Model(load(name)), 20.0)
        return [step_name for step_name, _ in steps]

    def test_only_the_lm_polish_is_removed(self):
        for name in ("A_1.npz", "B_1.npz", "C_1.npz"):
            reviewed = self.steps(name)
            self.assertIn("polish lm", reviewed)
            self.assertEqual(self.steps(name, arm.drop_lm_polish), [s for s in reviewed if s != "polish lm"])

    def test_huber_recipe_keeps_warmup_gnc_and_lbfgsb(self):
        self.assertEqual(self.steps("C_1.npz", arm.drop_lm_polish), ["warmup (squared)", "gnc", "polish lbfgsb"])

    def test_solver_returns_a_feasible_layout(self):
        param = load("A_1.npz")
        x = arm.solver(param, 5.0)
        self.assertEqual(x.shape, (param.n, param.q))
        self.assertEqual(param.violation(x), 0.0)


if __name__ == "__main__":
    unittest.main()
