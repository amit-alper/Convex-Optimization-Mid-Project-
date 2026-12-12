"""Compare polishers from the same saved handoff under equal wall-clock budgets."""

import argparse
import csv
from math import isfinite
from pathlib import Path
from unittest.mock import patch

import numpy as np

import final.gnc_pipeline as gnc_v5
import problem
from core.budget import Budget
from core.derivatives import Model
from core.weights import w_for_loss
from optimizers import lbfgsb as lbfgsb_module
from optimizers.bb_pgd import bb_pgd
from optimizers.weighted_lm import LINEAR_SOLVERS, weighted_lm
from experiments.pipelines.paths import COURSE


class CountingModel(Model):
    def __init__(self, param, limit):
        super().__init__(param)
        self.objective_calls = self.gradient_calls = self.residual_calls = self.jacobian_calls = 0
        self.graded_evaluations = 0
        self.improvements = []
        self.limit = limit
        self.budget = None
        self._inside_objective = False

    def _observe(self, x, score):
        elapsed = self.budget.elapsed()
        self.graded_evaluations += 1
        best = self.improvements[-1][1] if self.improvements else np.inf
        if elapsed < self.limit and score < best and isfinite(score) and self.param.violation(x) == 0:
            self.improvements.append((elapsed, score))

    def objective(self, x):
        self.objective_calls += 1
        self._inside_objective = True
        try:
            score = super().objective(x)
        finally:
            self._inside_objective = False
        self._observe(x, score)
        return score

    def gradient(self, x):
        self.gradient_calls += 1
        return super().gradient(x)

    def residuals(self, x):
        self.residual_calls += 1
        r = super().residuals(x)
        if not self._inside_objective:
            # Weighted LM evaluates a fixed-weight surrogate from these same residuals.
            score = float(np.mean(problem.huber(r, self.delta))) if self.huber else float(0.5 * np.mean(r * r))
            self._observe(x, score)
        return r

    def jacobian(self, x):
        self.jacobian_calls += 1
        return super().jacobian(x)


def run_trial(name, limit, method, param, start, *, lbfgsb_options=None):
    model = CountingModel(param, limit)
    graded = w_for_loss(param.loss, param.delta)
    original_minimize = lbfgsb_module.minimize
    original_cg = LINEAR_SOLVERS["cg"]
    stop = {}
    cg_calls = 0

    def count_cg(*args, **kwargs):
        nonlocal cg_calls
        cg_calls += 1
        return original_cg(*args, **kwargs)

    def record_scipy_result(*args, **kwargs):
        if lbfgsb_options is not None:
            kwargs["options"] = {**kwargs["options"], **lbfgsb_options}
        result = original_minimize(*args, **kwargs)
        stop.update(message=str(result.message), iterations=int(result.nit), calls=int(result.nfev))
        return result

    with patch.dict(LINEAR_SOLVERS, cg=count_cg), patch.object(lbfgsb_module, "minimize", record_scipy_result):
        budget = Budget(model, limit, frac=1.0)
        model.budget = budget
        start_score = budget.offer(start, "start")
        if method == "BB-PGD":
            x = bb_pgd(model, start, budget)
        elif method == "weighted LM":
            x = weighted_lm(model, start, graded, budget, max_iters=10**9,
                            rtol=gnc_v5.CONFIG["polish_lm_rtol"], linear=gnc_v5.CONFIG["linear"])
        else:
            x = lbfgsb_module.lbfgsb(model, start, budget)
        runtime = budget.elapsed()

    assert param.violation(x) == 0 and param.violation(budget.best_x) == 0
    assert np.isclose(problem.objective(budget.best_x, param), budget.best_f, rtol=1e-12, atol=0)
    improvements = model.improvements
    if not improvements:
        raise RuntimeError("No feasible graded evaluation completed before the polishing cutoff")
    best_at, within_budget = improvements[-1]
    evaluations = [
        dict(instance=name, budget_s=limit, method=method, elapsed_s=seconds, best_evaluated=score)
        for seconds, score in improvements
    ]

    summary = dict(
        instance=name, budget_s=limit, method=method, runtime_s=runtime,
        start_objective=start_score, best_in_budget=within_budget, best_in_budget_at_s=best_at,
        final_objective=budget.best_f, returned_iterate_objective=problem.objective(x, param),
        improvement_pct=100 * (start_score - within_budget) / start_score,
        objective_calls=model.objective_calls, graded_evaluations=model.graded_evaluations, budget_offers=len(budget.log),
        gradient_calls=model.gradient_calls, residual_calls=model.residual_calls,
        jacobian_calls=model.jacobian_calls, cg_calls=cg_calls,
        scipy_iterations=stop.get("iterations", ""), scipy_evaluations=stop.get("calls", ""),
        stop=stop.get("message", ("deadline" if method == "L-BFGS-B" or runtime >= limit else "early stop")),
    )
    return summary, evaluations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("starts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tight-c1", action="store_true", help="test tighter L-BFGS-B stopping on C_1")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    instances = ("B_1", "C_1", "D_1")
    cases = [(name, limit) for limit in (1, 15) for name in instances] + [("C_1", 60)]
    methods = ("BB-PGD", "weighted LM", "L-BFGS-B")
    lbfgsb_options = None
    if args.tight_c1:
        cases = [("C_1", 60)]
        methods = ("L-BFGS-B",)
        lbfgsb_options = {"gtol": 1e-13, "ftol": 0.0}
    with (
        (args.output / "polish-trials.csv").open("x", newline="") as summary_file,
        (args.output / "polish-evaluations.csv").open("x", newline="") as trace_file,
    ):
        for name, limit in cases:
            param = problem.load(COURSE / "public" / f"{name}.npz")
            with np.load(args.starts / f"{name}.npz", allow_pickle=False) as saved:
                start = saved["x"]
                np.testing.assert_allclose(problem.objective(start, param), saved["objective"], rtol=0, atol=0)
            for method in methods:
                np.random.seed(0)
                row, evaluations = run_trial(name, limit, method, param, start, lbfgsb_options=lbfgsb_options)
                if summary_file.tell() == 0:
                    summary = csv.DictWriter(summary_file, fieldnames=row)
                    trace = csv.DictWriter(trace_file, fieldnames=evaluations[0])
                    summary.writeheader()
                    trace.writeheader()
                summary.writerow(row)
                trace.writerows(evaluations)
                summary_file.flush()
                trace_file.flush()
                print(f"{name} {limit:2d}s {method:11s} {row['runtime_s']:6.3f}s "
                      f"{row['best_in_budget']:.12g} "
                      f"({row['improvement_pct']:.6f}% gain), {row['stop']}", flush=True)


if __name__ == "__main__":
    main()
