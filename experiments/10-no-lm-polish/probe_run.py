"""One diagnostic run of one arm on one instance and budget; prints one JSON line.

    python -B experiments/10-no-lm-polish/probe_run.py ARM INSTANCE.npz BUDGET

Runs in its own process with one numerical thread, like the course runner, but outside it, so the
budget log and lifting reports are available. Not a score: it explains the course part.
"""

import json
import os
import sys
from math import isfinite
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "course_package"), str(ROOT / "solvers")]

import problem  # noqa: E402

MODULES = {"reviewed": "gnc_v5_lbfgsb_combined_lifting", "no_lm": "gnc_v5_lbfgsb_no_lm_polish"}


def gain(report):
    before, after = report.get("incumbent_objective"), report.get("retained_objective")
    return None if before is None or after is None or before <= 0 else 100 * (before - after) / before


def main():
    arm, path, budget = sys.argv[1], sys.argv[2], float(sys.argv[3])
    module = __import__(MODULES[arm])
    param = problem.load(path)
    started = perf_counter()
    x, run_budget = module.run(param, budget)
    seconds = perf_counter() - started
    log = run_budget.log
    upstream = [(t, f) for t, tag, f in log if isfinite(f) and not tag.startswith("lift ")]
    last = {}
    for t, tag, f in log:
        last[tag.split(" mu=")[0]] = (t, f)
    lifting = getattr(run_budget, "lifting_report", {}) or {}
    second = lifting.get("second_attempt", {})
    print(json.dumps({
        "arm": arm, "instance": Path(path).stem, "budget_s": budget, "objective": param.objective(x),
        "seconds": seconds, "gnc_end_s": last.get("gnc", (None,))[0],
        "lm_end_s": last.get("polish lm", (None,))[0], "upstream_end_s": max(t for t, _ in upstream),
        "upstream_best": min(f for _, f in upstream), "lift1_entry_s": lifting.get("entry_s"),
        "lift1_status": lifting.get("status"), "lift1_gain_pct": gain(lifting),
        "lift2_status": second.get("status"), "lift2_gain_pct": gain(second)}))


if __name__ == "__main__":
    main()
