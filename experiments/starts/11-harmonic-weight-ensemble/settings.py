"""Paths and single-thread setup shared by the parts of experiment 11.

Import this first: it pins the numerical libraries to one thread (as the grader does) before NumPy
loads, and puts the course package and solvers/ on the import path.
"""

import os
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

ROOT = Path(__file__).resolve().parents[3]
COURSE = ROOT / "course_package"
SOLVERS = ROOT / "solvers"
for path in (COURSE, SOLVERS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RESULTS = ROOT / "results" / "starts" / "11-harmonic-weight-ensemble"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
POSITIONS = RESULTS / "positions"         # final layouts, large: ignored by Git

INSTANCES = ("C_1", "C_2", "C_3", "D_1", "D_2", "D_3")
SIGMAS = (0.25, 0.5, 1.0)


def load(name):
    import problem
    return problem.load(COURSE / "public" / f"{name}.npz")
