"""Trace the optimization stages of both 2D evaluators at the course limits."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

import gnc_v5_lbfgsb as upstream
import gnc_v5_lbfgsb_lifting as integrated
import problem
from experiments.optimization_performance.profile_solver import write_csv
from optimizers import dimension_lifting as dim
from optimizers import height_recovery as recovery
from optimizers import lbfgsb as optimizer
from pipelines.paths import COURSE

from .fixed_work import INSTANCES, VARIANTS
from .fused_solver import use_polisher
from .measure import EvaluationProbe


class Stages:
    def __init__(self, variant):
        self.variant = variant
        self.pending = []
        self.started = None

    def record(self, stage, started, finished, deadline, *, entry=None, out=None, entry_score=None, score=None,
               best_before=None, best_after=None, probe=None, iterations=None, stop=None):
        counts = probe.fields() if probe is not None else dict.fromkeys(EvaluationProbe().fields())
        if iterations is not None:
            counts["iterations"] = iterations
        if stop is not None:
            counts["stop"] = stop
        self.pending.append((dict(stage=stage, entry_s=started - self.started, runtime_s=finished - started,
                                  remaining_at_entry_s=deadline - started, remaining_at_exit_s=deadline - finished,
                                  entry_objective=entry_score, exit_objective=score, best_before=best_before,
                                  best_after=best_after, **counts), entry, out))

    def polish(self, model, x, budget, **kwargs):
        stage = "recover2d" if isinstance(model, recovery.PlanarModel) else "lbfgsb2d"
        probe = EvaluationProbe()
        original = optimizer.minimize
        before = budget.best_f
        with patch.object(optimizer, "minimize", probe.wrap(original)):
            started = perf_counter()
            result = optimizer.lbfgsb(model, x, budget, fused=self.variant == "fused", **kwargs)
            finished = perf_counter()
        self.record(stage, started, finished, budget.deadline, entry=x, out=result, best_before=before,
                    best_after=budget.best_f, probe=probe)
        return result

    def install(self, stack):
        stack.enter_context(use_polisher(self.polish))
        original_recipe = upstream.recipe

        def recipe(model, limit):
            initialize, steps = original_recipe(model, limit)

            def init(model, budget):
                started = perf_counter()
                result = initialize(model, budget)
                self.record("initialization", started, perf_counter(), budget.deadline, entry=model.param.x0, out=result)
                return result

            def stage(name, step):
                def measured(model, x, budget):
                    offers, before = len(budget.log), budget.best_f
                    started = perf_counter()
                    result = step(model, x, budget)
                    finished = perf_counter()
                    self.record(name, started, finished, budget.deadline, entry=x, out=result, best_before=before,
                                best_after=budget.best_f, iterations=len(budget.log) - offers)
                    return result
                return measured

            return init, [(name, step if name == "polish lbfgsb" else stage(name, step)) for name, step in steps]

        stack.enter_context(patch.object(upstream, "recipe", recipe))
        prepare_lift, lift = integrated.prepare_lift, dim.optimize_lifted
        positive, finish = recovery.positive_stage, integrated.finish_lifting

        def measured_prepare(model, x, start_score, deadline, report):
            started = perf_counter()
            result = prepare_lift(model, x, start_score, deadline, report)
            if "curvature_s" in report:
                self.record("curvature", started, started + report["curvature_s"],
                            min(started + dim.CURVATURE_CAP_S, deadline), entry_score=start_score,
                            score=start_score, stop=report["curvature_stop"])
            return result

        def measured_lift(model, seed, seed_value, deadline, **kwargs):
            probe = EvaluationProbe()
            with patch.object(dim, "minimize", probe.wrap(dim.minimize)):
                started = perf_counter()
                result = lift(model, seed, seed_value, deadline, **kwargs)
                finished = perf_counter()
            self.record("lift3d", started, finished, deadline, entry_score=seed_value,
                        score=result[1], probe=probe, stop=result[3])
            return result

        def measured_positive(model, positions, bound, label, deadline):
            probe = EvaluationProbe()
            with patch.object(dim, "minimize", probe.wrap(dim.minimize)):
                started = perf_counter()
                result, report = positive(model, positions, bound, label, deadline)
                finished = perf_counter()
            self.record(label, started, finished, deadline, entry_score=report["seed_objective"],
                        score=report["objective"], probe=probe, stop=report["stop"])
            return result, report

        def measured_finish(model, budget, report):
            before = budget.best_f
            started = perf_counter()
            finish(model, budget, report)
            finished = perf_counter()
            self.record("lifting_total", started, finished, budget.deadline, entry_score=before,
                        score=budget.best_f, best_before=before, best_after=budget.best_f, stop=report["status"])

        stack.enter_context(patch.object(integrated, "prepare_lift", measured_prepare))
        stack.enter_context(patch.object(dim, "optimize_lifted", measured_lift))
        stack.enter_context(patch.object(recovery, "positive_stage", measured_positive))
        stack.enter_context(patch.object(integrated, "finish_lifting", measured_finish))

    def run(self, param, limit, output, name):
        np.random.seed(0)
        with ExitStack() as stack:
            self.install(stack)
            self.started = perf_counter()
            x, budget = integrated.run(param, limit)
            runtime = perf_counter() - self.started
        report = budget.lifting_report
        objective = problem.objective(x, param)
        assert param.violation(x) == 0 and np.isclose(objective, budget.best_f, rtol=1e-12, atol=0.)
        context = dict(instance=name, budget_s=limit, variant=self.variant)
        stages, positions = [], {"final": x}
        for row, start, end in sorted(self.pending, key=lambda p: p[0]["entry_s"]):
            for point, key in ((start, "entry_objective"), (end, "exit_objective")):
                if point is not None:
                    row[key] = problem.objective(point, param)
            if row["stage"] in ("lbfgsb2d", "recover2d"):
                positions[row["stage"] + "_start"] = start
                positions[row["stage"] + "_end"] = end
            stages.append(dict(**context, **row))
        prefix = output / f"{name}-{limit:g}s-{self.variant}"
        np.savez_compressed(f"{prefix}.npz", **positions)
        Path(f"{prefix}.json").write_text(json.dumps(report, default=np.generic.item, indent=2))
        print(f"{name} {limit:g}s {self.variant} {runtime:.3f}s objective={objective:.10g}", flush=True)
        return dict(**context, runtime_s=runtime, objective=objective, lifting=report["status"],
                    remaining_s=budget.deadline - (self.started + runtime), on_time=runtime <= limit), stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    limits = json.loads((COURSE / "package.json").read_text())["runs"]
    runs, stages = [], []
    for name in INSTANCES:
        param = problem.load(COURSE / "public" / f"{name}.npz")
        for limit in limits.values():
            for variant in (VARIANTS[::-1] if args.reverse else VARIANTS):
                run, trace = Stages(variant).run(param, limit, args.output, name)
                runs.append(run)
                stages.extend(trace)
    write_csv(args.output / "runs.csv", runs)
    write_csv(args.output / "stages.csv", stages)


if __name__ == "__main__":
    main()
