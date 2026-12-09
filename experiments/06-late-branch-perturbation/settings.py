"""Paths, single-thread setup and the variants of experiment 06.

Import this first: it pins the numerical libraries to one thread (as the grader does) before NumPy
loads, and puts the course package and solvers/ on the import path.
"""

import os
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

ROOT = Path(__file__).resolve().parents[2]
COURSE = ROOT / "course_package"
SOLVERS = ROOT / "solvers"
for path in (COURSE, SOLVERS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RESULTS = ROOT / "results" / "06-late-branch-perturbation"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
STATE = RESULTS / "state"                 # incumbents and soft modes, large: ignored by Git

INSTANCES = ("B_1", "B_2", "B_3", "C_1", "C_2", "C_3", "D_1", "D_2", "D_3")   # the Huber instances
UPSTREAM_BUDGET_S = 20.0                  # converged upstream (deterministic at this budget)
MODE_COUNT = 20                           # soft modes for the "modes" perturbation

# (kind, strength): weights -> sigma of the log-normal factors; modes and jitter -> RMS displacement
# per free sensor, in median measured edge lengths.
VARIANTS = (("weights", 0.5), ("weights", 1.0),
            ("modes", 0.5), ("modes", 1.0), ("modes", 2.0),
            ("jitter", 0.25), ("jitter", 0.5))


def load(name):
    import problem
    return problem.load(COURSE / "public" / f"{name}.npz")
