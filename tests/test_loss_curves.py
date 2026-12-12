"""Loss-curve figures from a synthetic objective-vs-time folder, without running a solver."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation import loss_curves as lc
from experiments.pipelines import objective_vs_time as ovt
from experiments.pipelines.convergence_trace import Trace
from experiments.pipelines.paths import COURSE


def write_trace(folder, instance, run, lifting):
    """Our solver's trace for one instance: two planar snapshots and the given lifting frames."""
    param_n = 1500
    trace = Trace(instance, "synthetic")
    trace.record(np.zeros((param_n, 2)), iteration=0, elapsed_s=1.0, stage="init")
    trace.record(np.zeros((param_n, 2)), iteration=1, elapsed_s=4.0, stage="Returned solution")
    for elapsed, stage, attempt in lifting:
        trace.record_lifting(np.zeros((param_n, 2)), elapsed_s=elapsed, stage=stage, attempt=attempt)
    trace.save(ovt.trace_path(folder, lc.SOLVER_FILES[0], instance, run))


class LossCurveTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def write_csv(self, run, rows):
        with (self.folder / f"objective-vs-time-{run}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=ovt.COLUMNS)
            writer.writeheader()
            for solver, instance, elapsed, objective in rows:
                writer.writerow(dict(solver=solver, instance=instance, run=run, budget_s=5, iteration=0,
                                     elapsed_s=elapsed, objective=objective, stage=""))

    def test_curves_start_at_x0_and_keep_the_best_objective_so_far(self):
        self.write_csv("short", [("final (solver.py)", "B_1.npz", 2.0, 3e-6), ("final (solver.py)", "B_1.npz", 1.0, 2e-6),
                                 ("final (solver.py)", "B_1.npz", 3.0, 1e-6), ("other", "B_1.npz", 1.0, 9e-6),
                                 ("levenberg_marquardt", "B_1.npz", 0.0, 5e-4)])
        curves = lc.load_curves(self.folder)
        self.assertEqual(set(curves), {("B_1.npz", "short", "final (solver.py)"),
                                       ("B_1.npz", "short", "levenberg_marquardt")})
        start = lc.start_objective("B_1.npz")
        self.assertGreater(start, 3e-6)
        self.assertEqual(curves["B_1.npz", "short", "final (solver.py)"],
                         [(0.0, start), (1.0, 2e-6), (2.0, 2e-6), (3.0, 1e-6)])
        # A curve that already starts at t = 0 gets no extra point.
        self.assertEqual(curves["B_1.npz", "short", "levenberg_marquardt"], [(0.0, 5e-4)])

    def write_resources(self, tag, rows):
        """A benchmark CSV next to the folder, as experiments.pipelines.benchmark writes it."""
        tables = self.folder.parent / "tables"
        tables.mkdir(exist_ok=True)
        fields = ["solver", "instance", "run", "budget_s", "seed", "status", "objective", "runtime_s", "peak_memory_mb"]
        with (tables / f"resources-{tag}-r1.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for solver, instance, run, peak in rows:
                writer.writerow(dict(solver=solver, instance=instance, run=run, budget_s=5, seed=0, status="ok",
                                     objective=1.0, runtime_s=1.0, peak_memory_mb=peak))

    def test_memory_is_solving_memory_median_over_budgets(self):
        self.folder = self.folder / "objective-vs-time-tag1"
        self.folder.mkdir()
        self.write_resources("tag1", [
            ("solver.py", "B_1.npz", "short", 90), ("solver.py", "B_1.npz", "long", 94),
            ("evaluation/import_only/final_imports.py", "B_1.npz", "short", 70),
            ("evaluation/import_only/final_imports.py", "B_1.npz", "long", 70),
            ("solvers/baselines/mds_pgd.py", "B_1.npz", "short", 80),
            ("evaluation/import_only/mds_pgd_imports.py", "B_1.npz", "short", 55)])
        memory, heading = lc.load_memory(self.folder)
        # Ours: 20 and 24 MB above its control (median 22); MDS-MAP + PGD: one run of 25 MB.
        self.assertEqual(memory, {("B_1.npz", "final (solver.py)"): (22.0, 20.0, 24.0),
                                  ("B_1.npz", "mds_pgd"): (25.0, 25.0, 25.0)})
        self.assertIn("Memory used by solving", heading)
        self.assertIn("Ours 70", heading)
        self.assertIn("min-max of up to 2 runs", heading)  # two runs for ours, one for MDS-MAP + PGD

    def test_memory_falls_back_to_peak_without_controls_and_is_absent_without_csvs(self):
        self.folder = self.folder / "objective-vs-time-tag2"
        self.folder.mkdir()
        self.assertIsNone(lc.load_memory(self.folder))
        self.write_resources("tag2", [("solver.py", "B_1.npz", "short", 90)])
        memory, heading = lc.load_memory(self.folder)
        self.assertEqual(memory, {("B_1.npz", "final (solver.py)"): (90.0, 90.0, 90.0)})
        self.assertTrue(heading.startswith("Peak memory"))

    def test_lifting_spans_skip_attempts_that_never_ran(self):
        write_trace(self.folder, "B_1.npz", "short", [
            (2.5, "Curvature analysis", 1), (3.5, "Height reduction h/8", 1),
            (3.9, "Retained planar point (improved)", 1), (3.9, "Attempt skipped (insufficient-time)", 2)])
        write_trace(self.folder, "B_2.npz", "short", [(4.0, "Retained planar point (insufficient-time)", 1)])
        self.assertEqual(lc.lifting_spans(self.folder, "B_1.npz", "short"), [(2.5, 3.9)])
        self.assertEqual(lc.lifting_spans(self.folder, "B_2.npz", "short"), [])
        self.assertEqual(lc.lifting_spans(self.folder, "B_3.npz", "short"), [])  # no trace

    def test_loss_line_names_the_loss_of_each_instance(self):
        self.assertEqual(lc.loss_line("A", ["A_1.npz", "A_2.npz", "A_3.npz"]), "Squared loss on every instance")
        line = lc.loss_line("B", ["B_1.npz", "B_2.npz"])
        self.assertTrue(line.startswith("Huber loss on every instance"))
        self.assertIn("(B_1)", line)
        self.assertIn("(B_2)", line)

    def test_one_figure_per_type_with_curves(self):
        self.assertTrue((COURSE / "public" / "B_1.npz").exists())
        rows = [(solver, instance, t, 10.0 / (1 + t)) for solver in lc.SOLVERS
                for instance in ("B_1.npz", "B_2.npz", "B_3.npz") for t in (0.5, 2.0, 4.0)]
        self.write_csv("short", rows)
        write_trace(self.folder, "B_1.npz", "short", [(2.5, "Bounded 3D lift", 1), (3.5, "Planar recovery candidate", 1)])
        out = self.folder / "figures"
        memory = ({(i, s): (20.0 + k, 19.0 + k, 22.0 + k) for k, s in enumerate(lc.SOLVERS)
                   for i in ("B_1.npz", "B_2.npz", "B_3.npz")},
                  "Memory used by solving")
        stem = lc.plot_family("B", self.folder, lc.load_curves(self.folder), out, memory)
        self.assertEqual(stem, out / "type-B")
        self.assertTrue((out / "type-B.png").stat().st_size > 0)
        self.assertTrue((out / "type-B.pdf").stat().st_size > 0)
        self.assertIsNone(lc.plot_family("A", self.folder, lc.load_curves(self.folder), out))


if __name__ == "__main__":
    unittest.main()
