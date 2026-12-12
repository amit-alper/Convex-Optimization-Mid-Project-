"""Core placement for the single-node evaluation, and the run comparison, without SLURM."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

from experiments.pipelines.paths import ROOT

sys.path.insert(0, str(ROOT / "evaluation"))
import compare_runs  # noqa: E402
from core_layout import layout  # noqa: E402

# wadi-like node: 2 sockets x 32 cores x 2 hyperthreads (cpu k and k + 64), one L3 per 4 cores.
WADI = {cpu: ((cpu % 64) // 32, (cpu % 64) // 4, cpu % 64) for cpu in range(128)}


class CoreLayoutTests(unittest.TestCase):
    def test_workers_get_whole_cores_on_separate_l3_caches_alternating_sockets(self):
        picked = layout(12, allowed=range(128), cpus=WADI)
        self.assertEqual(len(picked), 12)
        self.assertTrue(all(len(p) == 2 and p[1] == p[0] + 64 for p in picked))  # both hyperthreads
        self.assertEqual(len({WADI[p[0]][1] for p in picked}), 12)  # one L3 each
        self.assertEqual([WADI[p[0]][0] for p in picked[:4]], [0, 1, 0, 1])

    def test_only_allowed_cpus_and_fewer_workers_than_asked_when_cores_run_out(self):
        allowed = [0, 64, 1, 65, 4, 68]  # three cores: two on L3 0, one on L3 1
        picked = layout(12, allowed=allowed, cpus=WADI)
        self.assertEqual(picked, [[0, 64], [4, 68], [1, 65]])


class CompareRunsTests(unittest.TestCase):
    def write(self, tables, tag, rows):
        fields = ["solver", "instance", "run", "budget_s", "seed", "status", "objective", "runtime_s", "peak_memory_mb"]
        with (tables / f"resources-{tag}-r1.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for solver, objective, runtime, memory in rows:
                writer.writerow(dict(solver=solver, instance="B_1.npz", run="short", budget_s=5, seed=0, status="ok",
                                     objective=objective, runtime_s=runtime, peak_memory_mb=memory))

    def test_relative_difference_overlap_and_course_tie(self):
        with tempfile.TemporaryDirectory() as folder:
            tables = Path(folder)
            self.write(tables, "seq", [("solver.py", 1.0, 4.0, 100), ("solver.py", 1.2, 4.2, 110),
                                       ("solvers/baselines/mds_pgd.py", 2.0, 4.5, 90),
                                       ("evaluation/import_only/final_imports.py", 0, 0, 80)])
            self.write(tables, "par", [("solver.py", 1.10001, 4.1, 105),
                                       ("solvers/baselines/mds_pgd.py", 2.5, 4.5, 90)])
            rows = {r["solver"]: r for r in compare_runs.compare(compare_runs.load(tables, "seq"),
                                                                 compare_runs.load(tables, "par"))}
        self.assertEqual(set(rows), {"final", "mds_pgd"})  # controls are left out
        final, pgd = rows["final"], rows["mds_pgd"]
        self.assertAlmostEqual(final["objective_rel_diff"], 1.10001 / 1.1 - 1)
        self.assertTrue(final["objective_tie"] and final["objective_overlap"])  # within 0.01% of the median
        self.assertAlmostEqual(pgd["objective_rel_diff"], 0.25)
        self.assertFalse(pgd["objective_tie"] or pgd["objective_overlap"])
        self.assertTrue(pgd["runtime_s_overlap"])


if __name__ == "__main__":
    unittest.main()
