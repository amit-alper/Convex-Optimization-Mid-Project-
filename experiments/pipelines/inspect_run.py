"""Run a budget-based solver in this process and show what each step did (not the official timing).

    python -B -m experiments.pipelines.inspect_run solvers/final/gnc_pipeline.py D_1 --time 5

The solver file needs run(param, max_time, *, verbose=False) -> (x, budget) with a core.budget.Budget,
as solvers/final/gnc_pipeline.py has. Prints the graded objective after each step and when it was reached, then,
for the returned point, the share of edges whose residual is beyond the GNC cutoff c_mult * delta (the
edges treated as wrong) and a histogram of the residuals.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

from experiments.pipelines.paths import COURSE


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("solver", type=Path)
    parser.add_argument("instance", help="public instance, e.g. D_1 or D_1.npz")
    parser.add_argument("--time", type=float, default=5.0)
    parser.add_argument("--all", action="store_true", help="print every offered point, not one line per step")
    args = parser.parse_args()

    sys.path.insert(0, str(COURSE))
    sys.path.insert(0, str(args.solver.resolve().parent))
    import problem

    spec = importlib.util.spec_from_file_location("inspected_solver", args.solver)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    name = args.instance if args.instance.endswith(".npz") else args.instance + ".npz"
    param = problem.load(COURSE / "public" / name)
    x, budget = module.run(param, args.time, verbose=args.all)

    print(f"{name}: n={param.n} |E|={len(param.dist)} loss={param.loss} delta={param.delta:.3g}")
    if recipe_error := getattr(budget, "recipe_error", None):
        print(f"  recipe construction failed: {recipe_error}")
    last = None
    for seconds, tag, f in budget.log:
        step = tag.split(" mu=")[0]
        if step != last:
            last = step
            print(f"  {seconds:6.2f}s  {tag:26s} f={f:.6e}")
    graded = problem.objective(problem.project(x, param), param)
    print(f"  final: f={budget.best_f:.6e} (from '{budget.best_tag}'), graded check {graded:.6e}, "
          f"total {budget.elapsed():.2f}s")

    r = np.abs(param.residuals(problem.project(x, param)))
    if param.loss == "huber":
        c = getattr(module, "CONFIG", {}).get("c_mult", 2.0) * param.delta
        print(f"  edges beyond c = {c:.3g}: {np.mean(r > c):.1%}; beyond delta: {np.mean(r > param.delta):.1%}")
        scale, unit = param.delta, "delta"
    else:
        scale, unit = np.median(r) or 1.0, "median"
    bins = np.array([0, 0.5, 1, 2, 3, 5, 10, 30, 100, np.inf]) * scale
    counts, _ = np.histogram(r, bins)
    print(f"  |residual| histogram (in units of {unit}):")
    for low, high, count in zip(bins[:-1] / scale, bins[1:] / scale, counts):
        print(f"    [{low:5.1f}, {high:5.1f})  {count / len(r):6.1%}  " + "#" * int(60 * count / len(r)))


if __name__ == "__main__":
    main()
