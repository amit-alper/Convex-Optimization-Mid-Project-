"""Import-only control for baseline 2 (solvers/baselines/levenberg_marquardt.py).

Loads exactly the same modules (NumPy, SciPy and our solver code) and returns x0 without solving.
Its peak memory is what the process holds before solving starts; plot.py subtracts it from the
solver's peak memory to get the memory used by solving.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "solvers"))

import baselines.levenberg_marquardt  # noqa: E402, F401  (imported for its memory, not called)


def solver(param, max_time):
    return param.x0.copy()
