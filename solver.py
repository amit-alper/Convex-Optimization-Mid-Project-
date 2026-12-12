"""Final submission entry point for the course grader.

Run inside the course package as `python test_solver.py solver.py`.
The submitted algorithm is `solver` from solvers/gnc_v5_lbfgsb_combined_lifting.py.
Every other solver in solvers/ and experiments/ is an experiment or a control,
not part of the submitted algorithm.
"""

import os
import sys

# The final solver's modules live in solvers/; put it on the path before importing them.
_SOLVERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "solvers")
if _SOLVERS not in sys.path:
    sys.path.insert(0, _SOLVERS)

from gnc_v5_lbfgsb_combined_lifting import solve  # noqa: E402  (solve also records traces)


def solver(param, max_time):
    return solve(param, max_time)


__all__ = ["solver", "solve"]
