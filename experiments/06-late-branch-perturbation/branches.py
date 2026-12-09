"""Part branches: many perturb-and-repolish branches from each saved incumbent, in parallel.

Every branch starts from the same incumbent (state/<instance>.npz, made by the incumbents part).
Branches are deterministic given (instance, variant, seed). Their scores are what this part is for;
their times are inflated by running in parallel, so analysis.py takes branch costs from the solo
calibration runs instead.

Writes tables/branches.csv.
"""

import csv
from concurrent.futures import ProcessPoolExecutor

from branching import run_branch
from settings import INSTANCES, TABLES, VARIANTS


def run_job(job):
    return run_branch(*job)


def measure(seeds, workers, instances=INSTANCES):
    plan = [(instance, kind, strength, seed) for instance in instances for kind, strength in VARIANTS
            for seed in range(seeds)]
    with (TABLES / "branches.csv").open("w", newline="", encoding="utf-8") as output, \
            ProcessPoolExecutor(workers) as pool:
        writer = None
        for done, row in enumerate(pool.map(run_job, plan), 1):
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            output.flush()
            print(f"[{done}/{len(plan)}] {row['instance']} {row['kind']} {row['strength']:g} seed {row['seed']}: "
                  f"{row['gain_pct']:+.3f}%", flush=True)
