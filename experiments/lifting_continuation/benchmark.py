"""Compare abrupt and gradual recovery on identical 3D configurations."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

import problem
from core.budget import Budget
from experiments.pipelines.paths import COURSE

from experiments.dimension_lifting.benchmark import (
    BUDGET_S,
    INSTANCES,
    write_csv,
)
from optimizers.dimension_lifting import HEIGHT_LIMIT, at_height, prepare_lift
from optimizers.height_recovery import FINAL_RESERVE_S, PlanarModel, peak_height

from .recovery import run_trial


def validate_lift(param, lifted):
    if (lifted.shape != (param.n, 3) or param.violation(lifted[:, :2]) != 0
            or not np.all(lifted[param.anchor, 2] == 0) or not np.all(np.isfinite(lifted))
            or peak_height(lifted) > HEIGHT_LIMIT):
        raise ValueError("Expected a feasible 3D configuration with fixed anchors")


def lift_once(param, incumbent):
    started = perf_counter()
    model = PlanarModel(param)
    budget = Budget(model, BUDGET_S, frac=1.0, t0=started)
    budget.offer_scored(incumbent, model.objective(incumbent), "incumbent")
    report = dict(curvature_s=None, curvature_stop=None, coincident=None, cusp_edges=None, verified_modes=None,
                  lift_s=None, lift_seed_objective=None, lift_objective=None, lift_stop=None,
                  lift_evaluations=None, seed_peak_height=None, peak_height=None, rms_height=None)
    _, lifted = prepare_lift(model, incumbent, budget.best_f, budget.deadline - FINAL_RESERVE_S, report)
    if lifted is None:
        lifted = at_height(incumbent, param.free, np.zeros(len(param.free)))
    validate_lift(param, lifted)
    report["preparation_s"] = perf_counter() - started
    return model, lifted, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incumbents", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--saved-lifts", type=Path, help="compare recovery alone from the archived lifted points")
    mode.add_argument("--complete", action="store_true", help="charge a shared live lift to both 10 s trials")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trials, stages, preparation = [], [], []
    for name in INSTANCES:
        param = problem.load(COURSE / "public" / f"{name}.npz")
        with np.load(args.incumbents / f"{name}.npz", allow_pickle=False) as saved:
            incumbent = saved["x"]
            incumbent_score = float(saved["objective"])
            assert param.violation(incumbent) == 0 and problem.objective(incumbent, param) == incumbent_score
        if args.complete:
            model, lifted, report = lift_once(param, incumbent)
            preparation.append(dict(instance=name, **report))
            charged_s = report["preparation_s"]
            limits = (BUDGET_S,)
            with (args.output / f"{name}-shared-lift.npz").open("xb") as target:
                np.savez_compressed(target, lifted=lifted, preparation_s=charged_s)
            print(f"{name} prepared shared lift in {charged_s:.3f}s", flush=True)
        else:
            with np.load(args.saved_lifts / f"{name}-lifting.npz", allow_pickle=False) as saved:
                lifted = saved["lifted"]
            validate_lift(param, lifted)
            model, charged_s, limits = None, 0., (2., 5.)
        for limit in limits:
            for method in ("abrupt", "gradual"):
                x, summary, trace = run_trial(param, incumbent, lifted, method, limit,
                                              preparation_s=charged_s, model=model,
                                              incumbent_score=incumbent_score)
                trials.append(dict(instance=name, **summary))
                stages.extend(dict(instance=name, method=method, budget_s=limit, **row) for row in trace)
                with (args.output / f"{name}-{limit:g}s-{method}.npz").open("xb") as target:
                    np.savez_compressed(target, x=x, objective=summary["final_objective"])
                print(f"{name} {limit:g}s {method}  {summary['runtime_s']:.3f}s  "
                      f"gain {summary['gain_pct']:+.8f}%  f={summary['final_objective']:.12g}", flush=True)
    write_csv(args.output / "trials.csv", trials)
    write_csv(args.output / "stages.csv", stages)
    if preparation:
        write_csv(args.output / "preparation.csv", preparation)


if __name__ == "__main__":
    main()
