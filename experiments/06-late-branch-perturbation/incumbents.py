"""Part incumbents: the shared starting point of every branch, and the lifting baseline.

Runs one instance at a time in this process, so the timed numbers are not slowed by other jobs:
  1. the converged upstream incumbent (gnc_v5_lbfgsb at 20 s, deterministic) and its soft modes,
     saved to state/<instance>.npz;
  2. the reviewed 20 s lifting policy (first lift, then the gated repeat) from that same incumbent,
     with the time the real solver would have left after upstream;
  3. a solo timing of two branches of every variant, so branch costs are measured like lifting, and
     the control: repolishing the incumbent with no perturbation (kind "none").

Writes tables/incumbents.csv, tables/lifting.csv and tables/calibration.csv.
"""

import csv
from time import perf_counter

import numpy as np

from branching import run_branch
from settings import INSTANCES, MODE_COUNT, STATE, TABLES, UPSTREAM_BUDGET_S, VARIANTS, load


CALIBRATION_SEEDS = (0, 1)


def write(name, rows):
    with (TABLES / name).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def lift_gain(report):
    before, after = report.get("incumbent_objective"), report.get("retained_objective")
    return None if before is None or after is None else 100 * (before - after) / before


def measure(instances=INSTANCES):
    import gnc_v5_lbfgsb
    from core.budget import Budget
    from core.derivatives import Model
    from gnc_v5_lbfgsb_repeated_lifting import finish_repeated_lifting
    from optimizers.perturb_repolish import soft_modes

    TABLES.mkdir(parents=True, exist_ok=True)
    STATE.mkdir(parents=True, exist_ok=True)
    incumbent_rows, lifting_rows, calibration_rows = [], [], []
    for instance in instances:
        param = load(instance)
        started = perf_counter()
        x, _ = gnc_v5_lbfgsb.run(param, UPSTREAM_BUDGET_S)
        upstream_s = perf_counter() - started
        score = param.objective(x)
        model = Model(param)
        started = perf_counter()
        modes = soft_modes(model, x, MODE_COUNT)
        modes_s = perf_counter() - started
        np.savez_compressed(STATE / f"{instance}.npz", incumbent=x, objective=score, modes=modes)
        incumbent_rows.append(dict(instance=instance, objective=score, upstream_s=upstream_s, modes_s=modes_s,
                                   median_edge=float(np.median(param.dist))))

        # The lifting policy gets what the real 20 s solver has left after upstream.
        budget = Budget(model, 20.0, t0=perf_counter() - upstream_s, incumbent=(x, score))
        report = {}
        started = perf_counter()
        finish_repeated_lifting(model, budget, report)
        second = report.get("second_attempt", {})
        lifting_rows.append(dict(
            instance=instance, lift1_status=report.get("status"), lift1_gain_pct=lift_gain(report),
            lift1_s=report.get("elapsed_s"), lift2_status=second.get("status"), lift2_gain_pct=lift_gain(second),
            lift2_s=second.get("elapsed_s"), lifting_s=perf_counter() - started, final_objective=budget.best_f,
            gain_pct=100 * (score - budget.best_f) / score, violation=param.violation(budget.best_x)))
        print(instance, f"upstream {upstream_s:.2f}s", f"lifting {lifting_rows[-1]['gain_pct']:+.3f}%",
              f"in {lifting_rows[-1]['lifting_s']:.2f}s", flush=True)

        state = (param, model, x, score, modes)
        calibration_rows.append(run_branch(instance, "none", 0.0, 0, state))   # does repolishing alone gain?
        for kind, strength in VARIANTS:
            for seed in CALIBRATION_SEEDS:
                calibration_rows.append(run_branch(instance, kind, strength, seed, state))
        write("incumbents.csv", incumbent_rows)
        write("lifting.csv", lifting_rows)
        write("calibration.csv", calibration_rows)
