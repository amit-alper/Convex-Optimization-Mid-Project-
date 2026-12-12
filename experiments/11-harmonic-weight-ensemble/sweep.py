"""Part sweep: run every start through the converged upstream pipeline (no lifting).

Upstream = gnc_v5_lbfgsb (warm-up, GNC, LM polish, L-BFGS-B) with only the rubber-band start
replaced (initialization/noisy_harmonic.with_start). At a 20 s budget it converges in a few seconds
and returns the same result at any larger budget, so a run's score depends on the start only.

Writes tables/sweep.csv (one row per run) and positions/<instance>.npz (final layouts, untracked).
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from settings import RESULTS, TABLES, POSITIONS, load


EVAL_BUDGET_S = 20.0
STAGES = {"init": "init", "warmup": "warmup (squared)", "gnc": "gnc", "polish_lm": "polish lm"}
MATCH_SIGMA = 0.5          # the jitter control matches this sigma's rubber-band displacement
FIELDS = ("instance", "arm", "sigma", "seed", "repeat", "harmonic_rms", "start_rms_vs_ref",
          *(f"{stage}_objective" for stage in STAGES), *(f"{stage}_s" for stage in STAGES),
          "final_objective", "runtime_s", "violation")


def jobs(instances, sigmas, k, repeats):
    for instance in instances:
        for repeat in range(repeats):
            yield dict(instance=instance, arm="sigma", sigma=0.0, seed=0, repeat=repeat)
        for sigma in sigmas:
            for seed in range(k):
                yield dict(instance=instance, arm="sigma", sigma=sigma, seed=seed, repeat=0)
        for seed in range(k):
            yield dict(instance=instance, arm="jitter", sigma=MATCH_SIGMA, seed=seed, repeat=0)


def key(job):
    return f"{job['arm']}_{job['sigma']:g}_{job['seed']}_{job['repeat']}"


def rms(a, b, free):
    d = a[free] - b[free]
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def run_job(job):
    """Run one start through upstream; returns (row, final layout)."""
    import final.lbfgsb_polish as gnc_v5_lbfgsb
    from core.derivatives import Model
    from final.gnc_pipeline import CONFIG
    from initialization.noisy_harmonic import (jittered_harmonic_start, noisy_harmonic,
                                               noisy_harmonic_start, with_start)
    from initialization.rubber_band import harmonic_start, spread_rubber_band_start
    from functools import partial

    param = load(job["instance"])
    base = harmonic_start(param)
    matched = noisy_harmonic(param, job["sigma"], job["seed"])
    harmonic_rms = rms(matched, base, param.free)       # how far the weights moved the rubber band
    if job["arm"] == "sigma":
        start = partial(noisy_harmonic_start, sigma=job["sigma"], seed=job["seed"])
    else:
        start = partial(jittered_harmonic_start, scale=harmonic_rms, seed=job["seed"])
    start_rms = rms(start(Model(param), None), spread_rubber_band_start(param), param.free)

    started = perf_counter()
    x, budget = gnc_v5_lbfgsb.run(param, EVAL_BUDGET_S, wrap_recipe=with_start(start, CONFIG["spread_min"]))
    runtime = perf_counter() - started

    last = {}
    for elapsed, tag, score in budget.log:      # the pipeline offers each step's output under its name
        last[tag] = (elapsed, score)
    row = dict(job, harmonic_rms=harmonic_rms, start_rms_vs_ref=start_rms,
               final_objective=param.objective(x), runtime_s=runtime, violation=param.violation(x))
    for stage, tag in STAGES.items():
        elapsed, score = last.get(tag, (None, None))
        row[f"{stage}_objective"], row[f"{stage}_s"] = score, elapsed
    return row, x


def measure(instances, sigmas, k, repeats, workers):
    TABLES.mkdir(parents=True, exist_ok=True)
    POSITIONS.mkdir(parents=True, exist_ok=True)
    plan = list(jobs(instances, sigmas, k, repeats))
    layouts = {instance: {} for instance in instances}
    with (TABLES / "sweep.csv").open("w", newline="", encoding="utf-8") as output, \
            ProcessPoolExecutor(workers) as pool:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        for done, (row, x) in enumerate(pool.map(run_job, plan), 1):
            writer.writerow(row)
            layouts[row["instance"]][key(row)] = x
            print(f"[{done}/{len(plan)}] {row['instance']} {key(row)} {row['final_objective']:.9e} "
                  f"{row['runtime_s']:.1f}s", flush=True)
    for instance, arrays in layouts.items():
        np.savez_compressed(POSITIONS / f"{instance}.npz", **arrays)
    print("wrote", (TABLES / "sweep.csv").relative_to(RESULTS.parents[1]))
