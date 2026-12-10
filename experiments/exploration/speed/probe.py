"""One run of the reviewed combined solver in this (fresh) process; prints one JSON line.

    python -B experiments/exploration/speed/probe.py C_3 5

The line holds the objective, the solver's seconds, the lift status and the stage log
[(seconds, tag, objective of the offered point)]. Used by course.py for the C_3 outlier probe.
"""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import load  # noqa: E402

import gnc_v5_lbfgsb_combined_lifting as combined  # noqa: E402
import problem  # noqa: E402

if __name__ == "__main__":
    name, budget = sys.argv[1], float(sys.argv[2])
    param = load(name)
    started = perf_counter()
    x, run_budget = combined.run(param, budget)
    seconds = perf_counter() - started
    value = problem.objective(problem.project(x, param), param)
    log = [(round(t, 4), tag, None if not float(v) < float("inf") else float(v)) for t, tag, v in run_budget.log]
    print(json.dumps({"objective": value, "seconds": seconds,
                      "lift": run_budget.lifting_report.get("status", ""), "log": log}))
