"""Compare three warm-up rules on a frozen clock with matched numerical work caps."""

import argparse
from contextlib import ExitStack
import csv
from dataclasses import asdict, dataclass
from functools import partial
from importlib import import_module
from itertools import groupby
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from experiments.team_integration import benchmark_initializer as bench
from experiments.team_integration import benchmark_trust_early as early
from pipelines.paths import COURSE, ROOT, SOLVERS


ARMS = (
    ("squared", "gnc_v5_lbfgsb_combined_lifting"),
    ("trusted_squared", "gnc_v5_lbfgsb_trusted_warmup"),
    ("huber", "gnc_v5_lbfgsb_huber_warmup"),
)
ARCHIVE = ROOT / "docs/benchmarks/trust-initializer-5a6102d/stages.jsonl"
PLANAR_EVALUATIONS = {"short": 80, "long": 400}
LM_SOLVE_ALLOWANCE_MULTIPLIER = 4
SPREAD_LM_ITERATIONS = 30
PLAN_FIELDS = bench.BALANCED_PLAN_FIELDS
LIFT_FIELDS = tuple(f"lift{i}_{field}" for i in (1, 2)
                    for field in ("status", "retained_objective", "gain_pct"))


@dataclass(frozen=True)
class WorkCaps:
    # One entry per inner round, followed by the final pass at mu=1.
    gnc_rounds: tuple[tuple[float, int], ...]
    polish_lm_iters: int
    lm_linear_solves: int
    planar_evaluations: int
    lift_evaluations: int
    positive_height_evaluations: int


def trial_plan(limits, *, instances=early.INSTANCES, reverse=False):
    return bench.balanced_trial_plan(limits, instances=instances, arms=ARMS, reverse=reverse)


def archived_caps(row, *, warmup_iters, inner_iters, final_iters):
    tags = (tag for _, tag, _ in row["budget_log"] if tag.startswith("gnc mu="))
    rounds = [(float(tag.split("=")[1]), sum(1 for _ in group)) for tag, group in groupby(tags)]
    if not rounds or rounds[-1][0] != 1.:
        raise ValueError("The reviewed trace must reach mu=1")
    _, terminal_offers = rounds.pop()
    rounds.extend(((1., min(terminal_offers, inner_iters)),
                   (1., min(max(0, terminal_offers - inner_iters), final_iters))))

    lm = next(call for call in row["stage_calls"] if call["stage"] == "polish lm")
    lm_iters = sum(tag == "polish lm" and lm["started_s"] <= at <= lm["finished_s"]
                   for at, tag, _ in row["budget_log"])
    total_iters = SPREAD_LM_ITERATIONS + warmup_iters + sum(cap for _, cap in rounds) + lm_iters
    lift = row["lifting"]
    recovery = min(stage["evaluations"] for stage in lift["recovery"] if stage["stage"] in ("h/2", "h/8"))
    return WorkCaps(gnc_rounds=tuple(rounds), polish_lm_iters=lm_iters,
                    lm_linear_solves=LM_SOLVE_ALLOWANCE_MULTIPLIER * total_iters,
                    planar_evaluations=PLANAR_EVALUATIONS[row["run"]], lift_evaluations=lift["lift_evaluations"],
                    positive_height_evaluations=recovery)


def replay_gnc(schedule, observe):
    from core.weights import w_geman_mcclure
    from problem import project

    def gnc(model, x, budget, c, *, time_share, local, return_weights, wrap_rule=None, **_options):
        if wrap_rule is not None or return_weights:
            raise ValueError("The warm-up controls use ordinary GNC")
        x = project(x, model.param)
        sub = budget.share(time_share)
        for index, (mu, cap) in enumerate(schedule):
            x = local(model, x, w_geman_mcclure(mu, c), sub, max_iters=cap, tag=f"gnc mu={mu:.3g}")
            observe(x, mu, schedule[0][0], sub, final=index == len(schedule) - 1)
        return x, None

    return gnc


class _EvaluationCapReached(Exception):
    pass


def capped_minimizer(minimize, cap, calls):
    """Limit actual evaluations, including any in the optimizer's final line search."""
    from scipy.optimize import OptimizeResult

    def run(evaluate, initial, **options):
        work = dict(evaluations=0, cap_reached=False)
        calls.append(work)

        def bounded(vector):
            if work["evaluations"] >= cap:
                raise _EvaluationCapReached
            work["evaluations"] += 1
            return evaluate(vector)

        try:
            return minimize(bounded, initial, **options)
        except _EvaluationCapReached:
            work["cap_reached"] = True
            return OptimizeResult(message="fixed evaluation cap")

    return run


def capped_lm(polish_cap, solve_cap, calls):
    """Share one attempted-solve allowance across every LM call in a replay."""
    from core.budget import SubBudget
    from optimizers import weighted_lm as lm

    remaining = solve_cap

    def run(model, x, rule, budget, *, max_iters, linear, tag, **options):
        if tag == "polish lm":
            max_iters = polish_cap
        solve = lm.LINEAR_SOLVERS[linear]
        parent = budget.parent if isinstance(budget, SubBudget) else budget
        log = parent.log if options.get("offer", True) else ()
        before = len(log)
        linear_solves = 0
        blocked = remaining == 0 and max_iters > 0

        def counted_solve(*args, **kwargs):
            nonlocal blocked, linear_solves, remaining
            if remaining == 0:
                # LM checks the cutoff before inspecting this result. Stop at the next attempt
                # so that the final allowed solve can still produce an accepted point.
                blocked = True
                return None
            remaining -= 1
            linear_solves += 1
            return solve(*args, **kwargs)

        local_budget = SimpleNamespace(expired=lambda: blocked or budget.expired(), offer=budget.offer)
        try:
            with patch.dict(lm.LINEAR_SOLVERS, {linear: counted_solve}):
                return lm.weighted_lm(model, x, rule, local_budget, max_iters=max_iters, linear=linear,
                                      tag=tag, **options)
        finally:
            calls.append(dict(tag=tag, cap=max_iters, offers=len(log) - before, linear_solves=linear_solves,
                              solve_cap_reached=blocked))

    return run


def fixed_run(solver, param, limit, caps, trace):
    """Run the native recipe and lifting dispatch without clock-driven differences."""
    import gnc_v5
    from core import pipeline
    from initialization import rubber_band
    from optimizers import dimension_lifting as lift, height_recovery as recovery, lbfgsb

    work = dict(lm=[], planar=[], bounded_lift=[], positive_height=[])
    observe = trace.round_observer(lambda _mu, _initial_mu: 0.)
    lm = capped_lm(caps.polish_lm_iters, caps.lm_linear_solves, work["lm"])
    planar = capped_minimizer(lbfgsb.minimize, caps.planar_evaluations, work["planar"])
    bounded = capped_minimizer(lift.minimize, caps.lift_evaluations, work["bounded_lift"])
    positive = capped_minimizer(lift.minimize, caps.positive_height_evaluations, work["positive_height"])

    def frozen_clock():
        return 0.

    with ExitStack() as stack:
        for module in list(sys.modules.values()):
            path = getattr(module, "__file__", None)
            if (getattr(module, "perf_counter", None) is perf_counter and path
                    and Path(path).resolve().is_relative_to(SOLVERS)):
                stack.enter_context(patch.object(module, "perf_counter", frozen_clock))
        stack.enter_context(patch.object(early, "perf_counter", frozen_clock))
        stack.enter_context(patch.object(gnc_v5, "gnc", replay_gnc(caps.gnc_rounds, observe)))
        stack.enter_context(patch.object(gnc_v5, "weighted_lm", lm))
        stack.enter_context(patch.object(rubber_band, "weighted_lm", lm))
        stack.enter_context(patch.object(lbfgsb, "minimize", planar))
        stack.enter_context(patch.object(lift, "optimize_lifted", partial(lift.optimize_lifted, minimizer=bounded)))
        stack.enter_context(patch.object(recovery, "optimize_lifted", partial(recovery.optimize_lifted, minimizer=positive)))
        stack.enter_context(patch.object(pipeline, "run_steps", trace.wrap_steps(pipeline.run_steps)))
        positions, budget = solver.run(param, limit, record=trace)
    return positions, budget, work


def compare(plan, output, checkout):
    sys.path[:0] = [str(SOLVERS), str(COURSE)]
    from common.runner import SINGLE_THREAD_ENV

    os.environ.update(SINGLE_THREAD_ENV, BLIS_NUM_THREADS="1")
    import numpy as np
    import gnc_v5
    import problem

    lm_iters = {key: gnc_v5.CONFIG[key] for key in ("warmup_iters", "inner_iters", "final_iters")}
    profiles = {}
    with ARCHIVE.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["arm"] == "reviewed" and row["instance"] in early.INSTANCES:
                profiles[row["instance"], row["run"]] = archived_caps(row, **lm_iters)

    output.mkdir(parents=True, exist_ok=True)
    directory = output / "geometry"
    directory.mkdir()
    with (output / "work-caps.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(source=str(ARCHIVE.relative_to(ROOT)), warmup_iters=gnc_v5.CONFIG["warmup_iters"],
                       cases={f"{name}/{run}": asdict(caps) for (name, run), caps in profiles.items()}),
                  stream, indent=2)
        stream.write("\n")

    fields = (*PLAN_FIELDS, "git_commit", "git_dirty", "init_objective", *bench.STAGE_TAGS,
              "upstream_best_objective", *LIFT_FIELDS, "objective", "violation",
              "lm_linear_solves", "lm_solve_cap", "lm_solve_cap_reached")
    initializations = {}
    with (output / "fixed-work.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for trial in plan:
            name, run = trial["instance"], trial["run"]
            param = problem.load(COURSE / "public" / name)
            solver = import_module(trial["solver"])
            np.random.seed(trial["seed"])
            trace = early.StageGeometry()
            trace.capture(param.x0, "course start", 0.)
            caps = profiles[name, run]
            positions, budget, work = fixed_run(solver, param, trial["budget_s"], caps, trace)

            frames = {frame["stage"]: frame for frame in trace.frames}
            warmup = "warmup (huber)" if trial["arm"] == "huber" else gnc_v5.WARMUP_STAGE
            required = ("init", warmup, "gnc", "GNC final pass", "polish lm", "polish lbfgsb", "upstream incumbent")
            if budget is None or budget.recipe_error or any(stage not in frames for stage in required):
                raise RuntimeError(f"Incomplete recipe for {name}/{run}/{trial['arm']}")
            initial = trace.positions[frames["init"]["positions_key"]]
            np.testing.assert_array_equal(initial, initializations.setdefault((name, run), initial))
            np.testing.assert_array_equal(positions, budget.best_x)
            score = problem.objective(positions, param)
            violation = param.violation(positions)
            if violation != 0 or not np.isfinite(score) or not np.isclose(score, budget.best_f, rtol=1e-12, atol=0.):
                raise RuntimeError(f"Invalid incumbent for {name}/{run}/{trial['arm']}")
            reports = (budget.lifting_report, budget.lifting_report.get("second_attempt", {}))
            if any(report.get("status") in {"lifting-error", "no-incumbent", "insufficient-time"} for report in reports):
                raise RuntimeError(f"Incomplete lifting for {name}/{run}/{trial['arm']}")

            lm_solves = sum(call["linear_solves"] for call in work["lm"])
            if lm_solves > caps.lm_linear_solves:
                raise RuntimeError(f"LM solve cap exceeded for {name}/{run}/{trial['arm']}")
            stem = f"{Path(name).stem}-{run}-{trial['arm']}-repeat{trial['repeat']}"
            trace.save(directory / stem, param,
                       dict(**trial, **checkout, work=work, best_tag=budget.best_tag,
                            budget_log=budget.log, lifting=budget.lifting_report))
            stage_frames = dict(bench.STAGE_TAGS, init_objective="init", warmup_objective=warmup,
                                upstream_best_objective="upstream incumbent")
            stage_scores = {field: frames[stage]["objective"] for field, stage in stage_frames.items()}
            lift_metrics = bench.stage_metrics(budget)
            writer.writerow(dict(**trial, **checkout, **stage_scores, objective=score, violation=violation,
                                 lm_linear_solves=lm_solves, lm_solve_cap=caps.lm_linear_solves,
                                 lm_solve_cap_reached=any(call["solve_cap_reached"] for call in work["lm"]),
                                 **{field: lift_metrics[field] for field in LIFT_FIELDS}))
            stream.flush()
            print(f"{name} {run} repeat {trial['repeat']} position {trial['order']} {trial['arm']} {score:.10g}",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "fixed"))
    parser.add_argument("--output", type=Path, help="output directory for fixed mode")
    parser.add_argument("--only", nargs="+", choices=early.INSTANCES, default=early.INSTANCES)
    parser.add_argument("--reverse", action="store_true", help="mirror each balanced arm order")
    args = parser.parse_args()

    limits = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"]
    plan = trial_plan(limits, instances=dict.fromkeys(args.only), reverse=args.reverse)
    if args.mode == "plan":
        writer = csv.DictWriter(sys.stdout, fieldnames=PLAN_FIELDS)
        writer.writeheader()
        writer.writerows(plan)
        return
    if args.output is None:
        parser.error("--output is required in fixed mode")
    compare(plan, args.output, bench.git_metadata())


if __name__ == "__main__":
    main()
