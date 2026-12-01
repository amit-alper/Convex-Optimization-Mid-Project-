"""Benchmark one height lift per saved incumbent under the 10 s wall-clock budget."""

import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

import problem
from core.budget import Budget, SubBudget
from core.derivatives import Model
from optimizers.lbfgsb import lbfgsb
from pipelines.paths import COURSE

from .lift import grounded_height_hessian, optimize_lifted, score_before, seed_height, smallest_modes, verify_modes


INSTANCES = ("B_1", "C_1", "D_1")
BUDGET_S = 10.0
CURVATURE_CAP_S = 2.0
LIFT_SHARE = 0.65
FINAL_RESERVE_S = 0.015


class PlanarModel(Model):
    def objective(self, x):
        return problem.objective(x, self.param)


class PlanarStageBudget(Budget):
    """Admit only scores completed within this experimental planar stage."""

    def offer_scored(self, x, f, tag="", *, evaluated_at=None):
        if evaluated_at is None:
            evaluated_at = self.t0 + self.elapsed()
        if evaluated_at < self.deadline:
            return super().offer_scored(x, f, tag, evaluated_at=evaluated_at)
        return f


def prepare_lift(model, x, budget, deadline, summary):
    param = model.param
    started = perf_counter()
    curvature_deadline = min(started + CURVATURE_CAP_S, deadline)
    if started >= curvature_deadline:
        summary.update(curvature_stop="curvature deadline", lift_stop="work deadline")
        return [], None
    hessian = grounded_height_hessian(model, x)
    modes, status = smallest_modes(hessian, curvature_deadline)
    verify_modes(param, x, budget.best_f, hessian, modes, curvature_deadline)
    summary.update(curvature_s=perf_counter() - started, curvature_stop=status,
                   coincident=hessian.coincident, cusp_edges=len(hessian.cusp_edges),
                   verified_modes=sum(mode.verified for mode in modes))
    mode = next((mode for mode in modes if mode.verified), None)
    if mode is None:
        summary["lift_stop"] = "no verified negative mode"
        return modes, None

    started = perf_counter()
    if started >= deadline:
        summary["lift_stop"] = "work deadline"
        return modes, None
    lift_deadline = started + LIFT_SHARE * (deadline - started)
    seed, seed_score = seed_height(param, x, mode, budget.best_f, lift_deadline)
    summary["lift_seed_objective"] = seed_score
    if seed is None:
        summary.update(lift_s=perf_counter() - started, lift_stop="no downhill finite seed")
        return modes, None
    lifted, value, evaluations, stop = optimize_lifted(model, seed, seed_score, lift_deadline)
    summary.update(lift_s=perf_counter() - started, lift_objective=value, lift_stop=stop,
                   lift_evaluations=evaluations, seed_peak_height=float(np.max(np.abs(seed[:, 2]))),
                   peak_height=float(np.max(np.abs(lifted[:, 2]))),
                   rms_height=float(np.sqrt(np.mean(lifted[param.free, 2] ** 2))))
    return modes, lifted


def lift_and_polish(model, x, budget, deadline, summary):
    modes, lifted = prepare_lift(model, x, budget, deadline, summary)
    if lifted is None:
        return modes, lifted
    drop_started = perf_counter()
    if drop_started >= deadline:
        return modes, lifted
    dropped = lifted[:, :2].copy()
    scored = score_before(model.objective, dropped, deadline)
    summary["drop_s"] = perf_counter() - drop_started
    if scored is None:
        return modes, lifted
    drop_score, drop_at = scored
    summary["drop_objective"] = drop_score
    if drop_score < budget.best_f:
        budget.offer_scored(dropped, drop_score, "drop", evaluated_at=drop_at)

    polish_started = perf_counter()
    local = PlanarStageBudget(model, deadline - drop_started, frac=1.0, t0=drop_started)
    local.offer_scored(dropped, drop_score, "drop", evaluated_at=drop_at)
    lbfgsb(model, dropped, local)
    summary.update(polished_objective=local.best_f, polish_s=perf_counter() - polish_started)
    if local.best_f < budget.best_f:
        elapsed, _, _ = min(local.log, key=lambda entry: entry[2])
        budget.offer_scored(local.best_x, local.best_f, "polished", evaluated_at=drop_started + elapsed)
    return modes, lifted


def run_trial(param, x, method, limit=BUDGET_S):
    started = perf_counter()
    model = PlanarModel(param)
    budget = Budget(model, limit, frac=1.0, t0=started)
    deadline = budget.deadline - FINAL_RESERVE_S
    start_score = model.objective(x)
    budget.offer_scored(x, start_score, "incumbent")
    summary = dict(method=method, budget_s=limit, start_objective=start_score, setup_s=budget.elapsed(),
                   curvature_s=0., curvature_stop=None, coincident=None, cusp_edges=None, verified_modes=None,
                   lift_s=0., lift_seed_objective=None, lift_objective=None, lift_stop=None, lift_evaluations=None,
                   seed_peak_height=None, peak_height=None, rms_height=None, drop_s=0., drop_objective=None,
                   polish_s=0., polished_objective=None)
    modes, lifted = [], None
    if method == "continued":
        polish_started = perf_counter()
        lbfgsb(model, x, SubBudget(budget, deadline))
        summary.update(polish_s=perf_counter() - polish_started, polished_objective=budget.best_f)
    else:
        modes, lifted = lift_and_polish(model, x, budget, deadline, summary)
    if param.violation(budget.best_x) != 0 or problem.objective(budget.best_x, param) != budget.best_f:
        raise RuntimeError("The retained point failed the course feasibility or score check")
    runtime = budget.elapsed()
    summary.update(runtime_s=runtime, on_time=runtime <= limit, final_objective=budget.best_f,
                   gain_pct=100 * (start_score - budget.best_f) / start_score, winner=budget.best_tag)
    return budget.best_x, summary, modes, lifted


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def compare(trials, archived):
    with archived.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    results = []
    for trial in trials:
        results.append(dict(instance=trial["instance"], method=trial["method"], seeds=1,
                            min_gain_pct=trial["gain_pct"], median_gain_pct=trial["gain_pct"],
                            max_gain_pct=trial["gain_pct"], median_runtime_s=trial["runtime_s"]))
        if trial["method"] != "lifting":
            continue
        for method in ("unstructured", "graph-patch"):
            group = [r for r in records if r["instance"] == trial["instance"] and r["method"] == method
                     and float(r["budget_s"]) == BUDGET_S]
            if len(group) != 3 or any(float(r["start_objective"]) != trial["start_objective"] for r in group):
                raise ValueError("Archived comparisons must use the same incumbents and budget")
            gains = [float(r["gain_pct"]) for r in group]
            times = [float(r["runtime_s"]) for r in group]
            results.append(dict(instance=trial["instance"], method=method, seeds=len(group),
                                min_gain_pct=min(gains), median_gain_pct=median(gains),
                                max_gain_pct=max(gains), median_runtime_s=median(times)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incumbents", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--perturbations", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trials, mode_rows = [], []
    for name in INSTANCES:
        param = problem.load(COURSE / "public" / f"{name}.npz")
        with np.load(args.incumbents / f"{name}.npz", allow_pickle=False) as saved:
            x = saved["x"]
            assert param.violation(x) == 0 and problem.objective(x, param) == saved["objective"]
        for method in ("continued", "lifting"):
            result, summary, modes, lifted = run_trial(param, x, method)
            trials.append(dict(instance=name, **summary))
            for k, mode in enumerate(modes, start=1):
                mode_rows.append(dict(instance=name, mode=k, eigenvalue=mode.eigenvalue, rayleigh=mode.rayleigh,
                                      eigen_residual=mode.eigen_residual, probe_scale=mode.probe_scale,
                                      finite_difference=mode.finite_difference, verified=mode.verified))
            with (args.output / f"{name}-{method}.npz").open("xb") as target:
                np.savez_compressed(target, x=result, objective=summary["final_objective"],
                                    lifted=lifted if lifted is not None else np.empty((0, 3)),
                                    modes=np.stack([mode.vector for mode in modes]) if modes else np.empty((0, len(param.free))))
            print(name, method, f"{summary['runtime_s']:.3f}s", f"gain {summary['gain_pct']:+.8f}%",
                  f"verified modes {summary['verified_modes']}", flush=True)
    write_csv(args.output / "trials.csv", trials)
    write_csv(args.output / "modes.csv", mode_rows)
    write_csv(args.output / "comparison.csv", compare(trials, args.perturbations))


if __name__ == "__main__":
    main()
