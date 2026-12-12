"""Final-position figures from synthetic positions, without running a solver."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation import final_positions as fp
from experiments.pipelines.paths import COURSE


class FinalPositionTests(unittest.TestCase):
    def test_short_number_rounds_to_three_significant_digits(self):
        self.assertEqual(fp.short_number(0.123456), "0.123")
        self.assertEqual(fp.short_number(1.23456), "1.23")
        self.assertEqual(fp.short_number(4.3029e-6), r"$4.30 \times 10^{-6}$")
        self.assertEqual(fp.short_number(9.9996e-5), r"$1.00 \times 10^{-4}$")
        self.assertEqual(fp.short_number(0.0), "0")

    def test_figure_has_one_titled_panel_per_solver_and_marks_invalid_runs(self):
        problem = fp.load_problem()
        instance = COURSE / "public" / "A_1.npz"
        param = problem.load(instance)
        start = problem.project(param.x0, param)
        positions = {key: start for key in fp.SOLVERS}
        positions["levenberg_marquardt"] = None
        fig = fp.make_figure(problem, param, instance, positions, "short")
        titles = [ax.get_title() for ax in fig.axes]
        self.assertEqual(len(titles), len(fp.SOLVERS))
        self.assertIn(fp.short_number(problem.objective(start, param)), titles[0])
        self.assertIn("no valid solution", titles[1])
        self.assertTrue(titles[2].startswith("Our solver"))
        with tempfile.TemporaryDirectory() as folder:
            fig.savefig(Path(folder) / "A_1.pdf")
            self.assertGreater((Path(folder) / "A_1.pdf").stat().st_size, 0)

    def test_saved_positions_are_reused_for_the_same_budget(self):
        problem = fp.load_problem()
        instance = COURSE / "public" / "A_1.npz"
        param = problem.load(instance)
        x = problem.project(param.x0, param)
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "positions-A_1.npz"
            np.savez(cache, budget=5.0, mds_pgd=x, levenberg_marquardt=np.empty(0), final=x)
            positions = fp.load_or_run(problem, param, instance, 5.0, cache, rerun=False)
        self.assertIsNone(positions["levenberg_marquardt"])
        np.testing.assert_array_equal(positions["final"], x)


if __name__ == "__main__":
    unittest.main()
