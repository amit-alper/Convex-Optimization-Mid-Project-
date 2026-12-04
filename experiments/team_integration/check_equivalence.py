"""Emit a reproducible snapshot of the combined solver in one checkout."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from itertools import count
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np


CASES = (
    ("A_1", 5, True),
    ("A_1", 20, True),
    ("B_1", 5, True),
    ("B_1", 20, True),
    ("B_1", 20, False),
    ("D_1", 20, True),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    checkout = parser.parse_args().checkout.resolve()
    course = checkout / "course_package"
    solvers = checkout / "solvers"
    sys.path[:0] = [str(solvers), str(course)]
    import gnc_v5_lbfgsb_combined_lifting as combined
    import problem

    # Give the real numerical routines the same work allowance in both processes.
    clock_modules = [
        module for module in sys.modules.values()
        if getattr(module, "__file__", None)
        and Path(module.__file__).resolve().is_relative_to(solvers)
        and getattr(module, "perf_counter", None) is perf_counter
    ]
    assert clock_modules
    for name, limit, repeat in CASES:
        param = problem.load(course / "public" / f"{name}.npz")
        np.random.seed(0)
        ticks = count()
        step = 0.0001 if limit == 5 else 0.001

        def clock():
            return next(ticks) * step

        with ExitStack() as stack:
            for module in clock_modules:
                stack.enter_context(patch.object(module, "perf_counter", clock))
            positions, budget = combined.run(param, limit, repeat_lift=repeat)
        assert budget.recipe_error is None, budget.recipe_error
        assert positions.shape == (param.n, param.q) and np.isfinite(positions).all()
        assert param.violation(positions) == 0 and budget.best_x is not None
        np.testing.assert_array_equal(positions, budget.best_x)
        assert budget.lifting_report["status"] not in {"no-incumbent", "lifting-error"}
        print(json.dumps(dict(instance=name, budget_s=limit, repeat_lift=repeat,
                              positions_sha256=sha256(positions.tobytes()).hexdigest(),
                              objective=problem.objective(positions, param), best_tag=budget.best_tag,
                              offers=budget.log, lifting=budget.lifting_report, clock_reads=next(ticks)),
                         sort_keys=True, default=np.generic.item), flush=True)


if __name__ == "__main__":
    main()
