"""Screen saved height directions or compare matched lifting escapes."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

import gnc_v5_lbfgsb_lifting as lifting
import gnc_v5_lbfgsb_short_lifting as short
import problem
from core.budget import Budget
from core.derivatives import Model
from optimizers import dimension_lifting as height
from optimizers.trust_guided_lifting import (
    prepare_six_unweighted_lift, prepare_trust_guided_lift, score_seed_at_peak, trust_modes,
)
from pipelines.benchmark import SEED, git_metadata
from pipelines.paths import COURSE


INSTANCES = ("B_1", "C_1", "D_1")
INCUMBENTS = Path(__file__).resolve().with_name("incumbents")
PREPARERS = {
    "original": None,
    "six-unweighted": prepare_six_unweighted_lift,
    "trust-guided": prepare_trust_guided_lift,
}
METHODS = tuple(PREPARERS)
WINDOWS = {"short": short.ESCAPE_BUDGET_S, "long": lifting.LIFT_CAP_S}
PEAK_FRACTIONS = (1., .5, .25)
SCREEN_FIELDS = (
    "instance", "source", "rank", "peak_fraction", "peak_height", "incumbent_objective",
    "proposal_eigenvalue", "original_rayleigh", "finite_difference", "curvature_verified",
    "lifted_objective", "descent", "gain_pct",
)
PLAN_FIELDS = ("instance", "run", "repeat", "seed", "order", "method", "escape_budget_s", "fused")
METRIC_FIELDS = (
    "lift_seed_objective", "lift_objective", "curvature_s", "original_candidates", "verified_modes",
    "trust_s", "trust_analysis_s", "trust_candidates", "trust_verified_modes",
    "seed_evaluations", "seed_selection_stop",
)
TRIAL_FIELDS = (
    *PLAN_FIELDS, "runtime_s", "on_time", "status", "incumbent_objective", "retained_objective", "gain_pct",
    "seed_source", *METRIC_FIELDS, "positions_file", "git_commit", "git_dirty",
)


def load_incumbent(directory, name):
    param = problem.load(COURSE / "public" / f"{name}.npz")
    with np.load(directory / f"{name}.npz", allow_pickle=False) as saved:
        x, score = saved["x"], float(saved["objective"])
    if param.q != 2 or param.violation(x) != 0. or not np.isfinite(score) or param.objective(x) != score:
        raise ValueError(f"{name} incumbent failed planar feasibility or course scoring")
    return Model(param), x, score


def screen_directions(model, x, start_score):
    """Evaluate the same number of directions per Hessian at every common peak."""
    param = model.param
    original = height.grounded_height_hessian(model, x)
    modes, stop = height.smallest_modes(original, np.inf)
    height.verify_modes(param, x, start_score, original, modes, np.inf)
    details = {}
    trusted = trust_modes(model, x, start_score, original, np.inf, details)
    count = min(height.MODE_COUNT, len(param.free))
    if len(modes) != count or len(trusted) != count:
        raise RuntimeError(f"Need {count} modes from each Hessian. Original returned {len(modes)} ({stop}), "
                           f"trust returned {len(trusted)} ({details['trust_stop']})")

    peak = height.seed_peak(param)
    for source, proposals in (("original", modes), ("trust", trusted)):
        for rank, mode in enumerate(proposals, 1):
            for fraction in PEAK_FRACTIONS:
                _, value = score_seed_at_peak(param, x, mode, peak * fraction, np.inf)
                yield dict(source=source, rank=rank, peak_fraction=fraction, peak_height=peak * fraction,
                           incumbent_objective=start_score, proposal_eigenvalue=mode.eigenvalue,
                           original_rayleigh=mode.rayleigh, finite_difference=mode.finite_difference,
                           curvature_verified=mode.verified, lifted_objective=value, descent=value < start_score,
                           gain_pct=100 * (start_score - value) / start_score if start_score > 0. else None)


def trial_plan(names, runs, repeats):
    for index, name in enumerate(names):
        for run in runs:
            for repeat in range(1, repeats + 1):
                offset = (index + repeat - 1) % len(METHODS)
                methods = METHODS[offset:] + METHODS[:offset]
                for order, method in enumerate(methods, 1):
                    yield dict(instance=name, run=run, repeat=repeat, seed=SEED, order=order, method=method,
                               escape_budget_s=WINDOWS[run], fused=run == "short")


def run_arm(model, x, score, trial):
    """Run one reviewed lift and recovery with the assigned seed proposal policy."""
    started = perf_counter()
    budget = Budget(model, trial["escape_budget_s"], frac=1., t0=started, incumbent=(x, score))
    report = {}
    prepare = PREPARERS[trial["method"]]
    finish = short.finish_short_lifting if trial["run"] == "short" else lifting.finish_lifting
    try:
        np.random.seed(trial.get("seed", SEED))
        finish(model, budget, report, prepare=prepare)
    except Exception as error:
        report.update(status="escape-error", error=f"{type(error).__name__}: {error}")
    return budget, report, perf_counter() - started


def benchmark(cases, plan, output):
    checkout = git_metadata()
    output.mkdir(parents=True, exist_ok=False)
    (output / "positions").mkdir()
    with (
        (output / "trials.csv").open("x", encoding="utf-8", newline="") as results,
        (output / "stages.jsonl").open("x", encoding="utf-8") as stages,
    ):
        writer = csv.DictWriter(results, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        for trial in plan:
            name, run, repeat, method = (trial[key] for key in ("instance", "run", "repeat", "method"))
            model, x, score = cases[name]
            budget, report, elapsed = run_arm(model, x, score, trial)
            retained = budget.best_f
            archive = Path("positions") / f"{name}-{run}-{repeat:02d}-{method}.npz"
            np.savez_compressed(output / archive, x=budget.best_x, objective=retained)
            metrics = {key: report.get(key) for key in METRIC_FIELDS}
            seed_source = report.get("seed_source", "original" if report.get("lift_seed_objective") is not None else None)
            writer.writerow(dict(**trial, **checkout, **metrics, runtime_s=elapsed,
                                 on_time=elapsed <= trial["escape_budget_s"], status=report["status"],
                                 incumbent_objective=score, retained_objective=retained, seed_source=seed_source,
                                 gain_pct=100 * (score - retained) / score if score > 0. else None,
                                 positions_file=str(archive)))
            stages.write(json.dumps({**trial, "report": report}, default=np.generic.item) + "\n")
            results.flush()
            stages.flush()
            print(f"{name} {run} repeat {repeat} {method}: {report['status']} in {elapsed:.3f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("screen", "plan", "timed"))
    parser.add_argument("output", type=Path, nargs="?", help="new screening CSV or timed results directory")
    parser.add_argument("--incumbents", type=Path, default=INCUMBENTS)
    parser.add_argument("--only", nargs="+", choices=INSTANCES, default=INSTANCES)
    parser.add_argument("--run", choices=("short", "long", "both"), default="both")
    parser.add_argument("--repeats", type=int, default=len(METHODS))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    names = tuple(dict.fromkeys(args.only))
    runs = tuple(WINDOWS) if args.run == "both" else (args.run,)
    if args.mode == "plan":
        writer = csv.DictWriter(sys.stdout, fieldnames=PLAN_FIELDS)
        writer.writeheader()
        writer.writerows(trial_plan(names, runs, args.repeats))
        return
    if args.output is None:
        parser.error("output is required for screen and timed modes")
    cases = {name: load_incumbent(args.incumbents, name) for name in names}
    if args.mode == "screen":
        rows = [dict(instance=name, **row) for name, case in cases.items() for row in screen_directions(*case)]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=SCREEN_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        benchmark(cases, trial_plan(names, runs, args.repeats), args.output)


if __name__ == "__main__":
    main()
