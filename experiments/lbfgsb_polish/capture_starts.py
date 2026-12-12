"""Save the point that the original 20 s recipe actually passes to BB-PGD."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import final.gnc_pipeline as gnc_v5
import problem
from experiments.pipelines.paths import COURSE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)

    for name in ("B_1", "C_1", "D_1"):
        param = problem.load(COURSE / "public" / f"{name}.npz")
        captured = []

        def capture(model, x, budget, **_):
            captured.append((x.copy(), budget.elapsed(), budget.best_f))
            return x

        np.random.seed(0)
        with patch.object(gnc_v5, "bb_pgd", capture):
            gnc_v5.run(param, 20)
        (x, elapsed, previous_best), = captured
        assert param.violation(x) == 0
        objective = problem.objective(x, param)
        path = args.destination / f"{name}.npz"
        with path.open("xb") as output:
            np.savez_compressed(
                output, x=x, objective=objective, upstream_budget_s=20, handoff_s=elapsed,
                upstream_best=previous_best, instance=name, revision="3153ccd",
            )
        print(f"{name} handoff at {elapsed:.3f}s, objective {objective:.12g}", flush=True)


if __name__ == "__main__":
    main()
