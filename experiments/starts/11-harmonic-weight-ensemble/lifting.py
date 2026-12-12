"""Part lifting: does an upstream gain survive the full 20 s solver, lifting included?

For each instance, the reviewed start (sigma = 0) and the three starts with the best upstream score
in tables/sweep.csv are run through the reviewed combined solver at the official 20 s budget, with only
the start replaced. These runs are timed, so each is repeated to show the timing noise.

Writes tables/lifting.csv.
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import isfinite
from time import perf_counter

from settings import TABLES, load


BUDGET_S = 20.0
BEST = 3
FIELDS = ("instance", "arm", "sigma", "seed", "rep", "upstream_converged", "upstream_best",
          "final_objective", "runtime_s", "violation", "lift1_entry_s", "lift1_status", "lift1_gain_pct",
          "lift2_status", "lift2_gain_pct")


def candidates(sweep_rows):
    by_instance = {}
    for row in sweep_rows:
        by_instance.setdefault(row["instance"], []).append(row)
    for instance, rows in by_instance.items():
        reference = next(r for r in rows if r["arm"] == "sigma" and float(r["sigma"]) == 0)
        noisy = [r for r in rows if not (r["arm"] == "sigma" and float(r["sigma"]) == 0)]
        noisy.sort(key=lambda r: float(r["final_objective"]))
        for row in [reference, *noisy[:BEST]]:
            yield dict(instance=instance, arm=row["arm"], sigma=float(row["sigma"]), seed=int(row["seed"]),
                       upstream_converged=float(row["final_objective"]))


def gain(report):
    before, after = report.get("incumbent_objective"), report.get("retained_objective")
    return None if before is None or after is None or before <= 0 else 100 * (before - after) / before


def run_job(job):
    import final.combined_solver as combined
    from final.gnc_pipeline import CONFIG
    from initialization.noisy_harmonic import (jittered_harmonic_start, noisy_harmonic, noisy_harmonic_start,
                                               with_start)
    from initialization.rubber_band import harmonic_start
    import numpy as np

    param = load(job["instance"])
    if job["arm"] == "sigma":
        start = partial(noisy_harmonic_start, sigma=job["sigma"], seed=job["seed"])
    else:
        moved = noisy_harmonic(param, job["sigma"], job["seed"]) - harmonic_start(param)
        scale = float(np.sqrt(np.mean(np.sum(moved[param.free] ** 2, axis=1))))
        start = partial(jittered_harmonic_start, scale=scale, seed=job["seed"])

    started = perf_counter()
    x, budget = combined.run(param, BUDGET_S, wrap_recipe=with_start(start, CONFIG["spread_min"]))
    runtime = perf_counter() - started
    upstream = min((s for _, tag, s in budget.log if isfinite(s) and not tag.startswith("lift ")), default=None)
    first = budget.lifting_report
    second = first.get("second_attempt", {})
    return dict(job, upstream_best=upstream, final_objective=param.objective(x), runtime_s=runtime,
                violation=param.violation(x), lift1_entry_s=first.get("entry_s"),
                lift1_status=first.get("status"), lift1_gain_pct=gain(first),
                lift2_status=second.get("status"), lift2_gain_pct=gain(second))


def measure(reps, workers):
    with (TABLES / "sweep.csv").open(encoding="utf-8") as source:
        plan = [dict(job, rep=rep) for job in candidates(csv.DictReader(source)) for rep in range(reps)]
    with (TABLES / "lifting.csv").open("w", newline="", encoding="utf-8") as output, \
            ProcessPoolExecutor(workers) as pool:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        for done, row in enumerate(pool.map(run_job, plan), 1):
            writer.writerow(row)
            print(f"[{done}/{len(plan)}] {row['instance']} {row['arm']} {row['sigma']:g} seed {row['seed']} "
                  f"rep {row['rep']}: {row['final_objective']:.9e} ({row['lift1_status']}) "
                  f"{row['runtime_s']:.1f}s", flush=True)
