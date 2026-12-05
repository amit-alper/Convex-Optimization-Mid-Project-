"""Replay the two starts with common optimizer work limits and a frozen deadline clock."""

import argparse
import csv
from contextlib import ExitStack
from functools import partial
from itertools import groupby
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize

ROOT = Path.cwd()
COURSE, SOLVERS = ROOT / "course_package", ROOT / "solvers"
sys.path[:0] = [str(SOLVERS), str(COURSE)]
import gnc_v5
import gnc_v5_lbfgsb_lifting as integrated
import problem
from core.budget import Budget
from core.derivatives import Model
from core.trust import SUSPECT_FROM, edge_scores
from core.weights import w_for_loss, w_geman_mcclure, w_squared
from initialization.mds import EMBED_SECONDS_PER_PAIR, MIN_STAGE_TIME, PATH_SECONDS_PER_WORK_UNIT
from initialization.trust_aware import trust_aware_start
from initialization.trusted_starts import trusted_mds_init
from optimizers import dimension_lifting as lifting, height_recovery as recovery, lbfgsb, weighted_lm as lm


CFG = gnc_v5.CONFIG
PLANAR_EVALUATIONS = {"short": 80, "long": 400}


def counted_lm(model, positions, rule, budget, *, cap, tag, **options):
    cg = lm.LINEAR_SOLVERS[CFG["linear"]]
    calls = 0

    def count(*args, **kwargs):
        nonlocal calls
        calls += 1
        return cg(*args, **kwargs)

    before = len(budget.log)
    with patch.dict(lm.LINEAR_SOLVERS, {CFG["linear"]: count}):
        x = lm.weighted_lm(model, positions, rule, budget, max_iters=cap,
                           linear=CFG["linear"], tag=tag, **options)
    return x, len(budget.log) - before, calls


def recorded_gnc(row):
    tags = (tag for _, tag, _ in row["budget_log"] if tag.startswith("gnc mu="))
    for tag, group in groupby(tags):
        mu, count = float(tag.split("=")[1]), len(list(group))
        inner = min(count, CFG["inner_iters"])
        yield mu, inner
        if mu == 1.0 and count > inner:
            yield mu, min(count - inner, CFG["final_iters"])


def graded_lm_cap(row):
    call = next(stage for stage in row["stage_calls"] if stage["stage"] == "polish lm")
    return sum(tag == "polish lm" and call["started_s"] <= seconds <= call["finished_s"]
               for seconds, tag, _ in row["budget_log"])


def limit_minimizer(cap, stop, stats, label):
    stats[label] = 0

    def run(function, initial, **kwargs):
        def count(vector):
            if stats[label] == cap:
                raise stop
            stats[label] += 1
            return function(vector)

        return minimize(count, initial, **kwargs)

    return run


def shared_lift_caps(rows, attempt):
    reports = [row["lifting"] for row in rows]
    if attempt == 2:
        reports = [report.get("second_attempt", {}) for report in reports]
    reports = [report for report in reports if report.get("lift_evaluations")]
    if not reports:
        return None
    caps = {"bounded": min(report["lift_evaluations"] for report in reports)}
    for stage in ("h/2", "h/8"):
        caps[stage] = min(item["evaluations"] for report in reports for item in report["recovery"]
                          if item["stage"] == stage)
    return caps


def run_lift(model, budget, caps, planar_cap, *, fused, attempt):
    stats = {}

    def lifted(label, m, seed, value, deadline, **options):
        minimizer = limit_minimizer(caps[label], lifting.DeadlineReached, stats, label)
        return lifting.optimize_lifted(m, seed, value, deadline, minimizer=minimizer, **options)

    def positive(m, x, bound, label, deadline, **options):
        return recovery.positive_stage(m, x, bound, label, deadline,
                                       optimize=partial(lifted, label), **options)

    def polish(m, x, b):
        minimizer = limit_minimizer(planar_cap, lbfgsb._DeadlineReached, stats, "zero")
        return lbfgsb.lbfgsb(m, x, b, fused=fused, minimizer=minimizer)

    report = {}
    integrated.finish_lifting(
        model, budget, report, polish=polish, cap_s=np.inf, min_remaining_s=0., attempt=attempt,
        prepare=partial(lifting.prepare_lift, curvature_cap_s=np.inf, optimize=partial(lifted, "bounded")),
        recover=partial(recovery.recover_planar, positive=positive),
    )
    return report.get("status"), stats


def downstream(model, warm, incumbent, schedule, lm_cap, profile, lift_caps):
    budget = Budget(model, np.inf, incumbent=incumbent)
    x = warm.copy()
    c = CFG["c_mult"] * model.delta
    gnc_steps = gnc_solves = 0
    for mu, cap in schedule:
        x, accepted, calls = counted_lm(model, x, w_geman_mcclure(mu, c), budget, cap=cap, tag="gnc")
        gnc_steps += accepted
        gnc_solves += calls
    gnc_score = model.objective(x)
    x, lm_steps, lm_solves = counted_lm(
        model, x, w_for_loss(model.param.loss, model.delta), budget,
        cap=lm_cap, rtol=CFG["polish_lm_rtol"], tag="graded lm",
    )
    lm_score = model.objective(x)
    stats = {}
    planar_cap = PLANAR_EVALUATIONS[profile]
    minimizer = limit_minimizer(planar_cap, lbfgsb._DeadlineReached, stats, "polish")
    lbfgsb.lbfgsb(model, x, budget, fused=profile == "short", minimizer=minimizer)
    upstream = budget.best_f
    retained = [None, None]
    lift_reports = []
    for attempt, caps in enumerate(lift_caps, 1):
        if caps is None or (lift_reports and lift_reports[-1][0] != "improved"):
            break
        lift_reports.append(run_lift(model, budget, caps, planar_cap, fused=profile == "short", attempt=attempt))
        retained[attempt - 1] = budget.best_f
    assert model.param.violation(budget.best_x) == 0
    assert np.isclose(problem.objective(budget.best_x, model.param), budget.best_f, rtol=1e-12, atol=0.)
    return dict(gnc_objective=gnc_score, gnc_steps=gnc_steps, gnc_cg_solves=gnc_solves,
                graded_lm_objective=lm_score, lm_steps=lm_steps, lm_cg_solves=lm_solves,
                lbfgsb_evaluations=stats["polish"], upstream_best=upstream,
                lift1_retained=retained[0], lift2_retained=retained[1], final_objective=budget.best_f,
                lift_work=json.dumps(lift_reports))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    archive = ROOT / "docs/benchmarks/trust-initializer-5a6102d/stages.jsonl"
    archived = {}
    for line in archive.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        archived[row["instance"], row["run"], row["arm"]] = row
    warmups, profiles, metadata = [], [], {}
    for name in ("B_1", "C_1", "D_1"):
        param = problem.load(COURSE / "public" / f"{name}.npz")
        model = Model(param)
        initial_budget = Budget(model, np.inf)
        starts = {
            "reviewed": gnc_v5.choose_start(model, initial_budget),
            "trust": trust_aware_start(model, initial_budget, fallback=gnc_v5.choose_start,
                                       spread_min=CFG["spread_min"]),
            "trusted_mds": trusted_mds_init(model, initial_budget),
        }
        n, m = model.n, model.n_edges
        estimate = max(MIN_STAGE_TIME, PATH_SECONDS_PER_WORK_UNIT * n * (n + m))
        estimate += max(MIN_STAGE_TIME, EMBED_SECONDS_PER_PAIR * n ** 2)
        scores = edge_scores(param)
        keep = scores < SUSPECT_FROM
        kept_degrees = np.bincount(param.edges[keep].ravel(), minlength=n)
        full_degrees = np.bincount(param.edges.ravel(), minlength=n)
        deficits = kept_degrees[param.free] < np.minimum(3, full_degrees[param.free])
        metadata[name] = dict(trusted_mds_guard_s=estimate, nodes=n, edges=m, mask_kept_before_repair=int(keep.sum()),
                              sensors_needing_degree_repair=int(deficits.sum()))
        warmed = {}
        for arm, x in starts.items():
            budget = Budget(model, np.inf)
            budget.offer(x, "init")
            warm, accepted, calls = counted_lm(model, x, w_squared(), budget, cap=CFG["warmup_iters"], tag="warmup")
            warmed[arm] = warm, (budget.best_x, budget.best_f)
            warmups.append(dict(instance=name, start=arm, initial_objective=model.objective(x),
                                warmup_objective=model.objective(warm), best_through_warmup=budget.best_f,
                                warmup_steps=accepted, warmup_cg_solves=calls))
        print(name, "starts and warm-up complete", flush=True)
        for profile in ("short", "long"):
            rows = [archived[f"{name}.npz", profile, arm] for arm in ("reviewed", "trust")]
            lm_cap = min(graded_lm_cap(row) for row in rows)
            lift_caps = [shared_lift_caps(rows, attempt) for attempt in (1, 2)]
            case = f"{name}/{profile}"
            metadata[case] = dict(graded_lm_cap=lm_cap, lift_caps=lift_caps,
                                  gnc_ladders={row["arm"]: list(recorded_gnc(row)) for row in rows})
            for row in rows:
                schedule = list(recorded_gnc(row))
                for arm in ("reviewed", "trust"):
                    warm, incumbent = warmed[arm]
                    # Use the reviewed ladder for matched lifting and the alternate ladder for a planar sensitivity check.
                    detail = downstream(model, warm, incumbent, schedule, lm_cap, profile,
                                        lift_caps if row["arm"] == "reviewed" else ())
                    profiles.append(dict(instance=name, profile=profile, start=arm, gnc_ladder=row["arm"], **detail))
                print(case, row["arm"], "ladder complete", flush=True)
    for filename, rows in (("warmups.csv", warmups), ("fixed-work.csv", profiles)):
        with (args.output / filename).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.output / "work-caps.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    with ExitStack() as stack:
        for module in list(sys.modules.values()):
            path = getattr(module, "__file__", None)
            if path and Path(path).resolve().is_relative_to(SOLVERS) and getattr(module, "perf_counter", None) is perf_counter:
                stack.enter_context(patch.object(module, "perf_counter", lambda: 0.))
        main()
