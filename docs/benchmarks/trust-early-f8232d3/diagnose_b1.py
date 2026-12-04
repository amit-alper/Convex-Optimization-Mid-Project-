"""Collect scalar stage traces for the three B_1 20-second trust comparisons."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))
from experiments.team_integration import benchmark_initializer as bench
from experiments.team_integration import benchmark_trust_early as early
from pipelines.paths import COURSE


def diagnose(trial, solver, param, limit, *, stream):
    import gnc_v5
    import numpy as np
    from core import pipeline
    from refinement.trust_early import trust_exponent

    trace = early.StageGeometry()
    exponent = trust_exponent if trial["arm"] in early.FADING_ARMS else lambda _mu, _initial: 0.
    with (
        patch.object(gnc_v5, "gnc", partial(gnc_v5.gnc, observe_round=trace.round_observer(exponent))),
        patch.object(pipeline, "run_steps", trace.wrap_steps(pipeline.run_steps)),
    ):
        result, budget = bench.run_stages(solver, param, limit)

    frames = []
    for frame in trace.frames:
        details = frame.copy()
        positions = trace.positions[details.pop("positions_key")]
        frames.append(dict(**details, objective=param.objective(positions)))
    record = dict(**trial, status=result["status"], runtime_s=result["time"], frames=frames)
    if budget is not None:
        record.update(budget_log=budget.log, best_tag=budget.best_tag, lifting=budget.lifting_report)
    stream.write(json.dumps(record, default=np.generic.item) + "\n")
    stream.flush()
    return result, budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    limits = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"]
    arms = {"trusted_squared", "trust_early", "trust_early_with_initializer"}
    plan = [trial for trial in early.trial_plan(limits, instances=("B_1.npz",))
            if trial["run"] == "long" and trial["repeat"] == 3 and trial["arm"] in arms]
    args.output.mkdir(parents=True)
    checkout = bench.git_metadata()
    with (
        (args.output / "stages.jsonl").open("x", encoding="utf-8") as traces,
        (args.output / "stages.csv").open("x", encoding="utf-8", newline="") as scores,
    ):
        bench.benchmark(plan, "stages", scores, checkout, plan_fields=early.PLAN_FIELDS,
                        stage_runner=partial(diagnose, stream=traces))


if __name__ == "__main__":
    main()
