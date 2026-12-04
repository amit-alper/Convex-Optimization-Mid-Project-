"""Emit a reproducible snapshot of the combined solver in one checkout."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from importlib import import_module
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
EARLY_CASES = tuple((instance, budget, True) for instance in ("B_1", "C_1", "D_1") for budget in (5, 20))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--solver-module", default="gnc_v5_lbfgsb_combined_lifting")
    initializer = parser.add_mutually_exclusive_group()
    initializer.add_argument("--pass-through", action="store_true", help="disable trust in the initializer entry point")
    initializer.add_argument("--trust-initializer", action="store_true", help="enable the archived initializer")
    parser.add_argument("--early-pilot", action="store_true", help="check B_1, C_1 and D_1 at both limits")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    cases = EARLY_CASES if args.early_pilot else CASES
    if args.only and not set(args.only) <= {name for name, _, _ in cases}:
        parser.error("--only must select instances in the chosen case set")
    checkout = args.checkout.resolve()
    course = checkout / "course_package"
    solvers = checkout / "solvers"
    sys.path[:0] = [str(solvers), str(course)]
    solver = import_module(args.solver_module)
    import problem

    assert Path(solver.__file__).resolve().parent == solvers
    assert Path(problem.__file__).resolve().parent == course
    # Give the real numerical routines the same work allowance in both processes.
    clock_modules = [
        module for module in sys.modules.values()
        if getattr(module, "__file__", None)
        and Path(module.__file__).resolve().is_relative_to(solvers)
        and getattr(module, "perf_counter", None) is perf_counter
    ]
    assert clock_modules
    options = {"trust_initializer": False} if args.pass_through else {}
    if args.trust_initializer:
        options["trust_initializer"] = True
    for name, limit, repeat in cases:
        if args.only and name not in args.only:
            continue
        param = problem.load(course / "public" / f"{name}.npz")
        np.random.seed(0)
        ticks = count()
        step = 0.0001 if limit == 5 else 0.001

        def clock():
            return next(ticks) * step

        with ExitStack() as stack:
            for module in clock_modules:
                stack.enter_context(patch.object(module, "perf_counter", clock))
            positions, budget = solver.run(param, limit, repeat_lift=repeat, **options)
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
