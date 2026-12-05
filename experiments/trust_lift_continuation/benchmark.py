"""Run fixed-work trust-lift pairs or prepare the subsequent equal-time comparison."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from pipelines.paths import COURSE, ROOT, SOLVERS

sys.path[:0] = [str(SOLVERS), str(COURSE)]
import gnc_v5_lbfgsb_lifting as integrated
import problem
from optimizers import dimension_lifting as height
from optimizers.height_recovery import PlanarModel, peak_height

from .continuation import Start, WorkCaps, run_arm


INSTANCES = ("B_1", "C_1", "D_1")
ARMS = ("restart-control", "trust-then-unweighted")
SOURCE = Path(__file__).resolve().parent
RECOVERY_COUNTS = ROOT / "experiments/fused_edge_evaluation/measurements/diagnostics/stages.csv"
PLAN_FIELDS = ("instance", "repeat", "order", "arm", "escape_budget_s")


def trial_plan(timed):
    for repeat in range(1, 3 if timed else 2):
        for index, name in enumerate(INSTANCES):
            shift = (index + repeat - 1) % len(ARMS)
            for order, arm in enumerate(ARMS[shift:] + ARMS[:shift], 1):
                yield dict(instance=name, repeat=repeat, order=order, arm=arm,
                           escape_budget_s=integrated.LIFT_CAP_S if timed else None)


def load_cases():
    with (SOURCE / "archived-long.jsonl").open(encoding="utf-8") as stream:
        archived = {row["instance"]: row["report"] for row in map(json.loads, stream)}
    with RECOVERY_COUNTS.open(encoding="utf-8", newline="") as stream:
        zero_counts = {row["instance"]: int(row["evaluations_attempted"]) for row in csv.DictReader(stream)
                       if row["budget_s"] == "20.0" and row["variant"] == "original" and row["stage"] == "recover2d"}

    for name in INSTANCES:
        param = problem.load(COURSE / "public" / f"{name}.npz")
        model = PlanarModel(param)
        report = archived[name]
        with np.load(SOURCE / "incumbents" / f"{name}.npz", allow_pickle=False) as saved:
            incumbent, value = saved["x"], float(saved["objective"])
        if (param.q != 2 or param.loss != "huber" or param.violation(incumbent) != 0 or not np.isfinite(value)):
            raise ValueError(f"Invalid planar fixture for {name}")
        if value != model.objective(incumbent) or value != report["incumbent_objective"]:
            raise ValueError(f"Archived incumbent score mismatch for {name}")

        hessian = height.grounded_height_hessian(model, incumbent)
        modes, stop = height.smallest_modes(hessian, np.inf)
        height.verify_modes(param, incumbent, value, hessian, modes, np.inf)
        verified = next((mode for mode in modes if mode.verified), None)
        if verified is None:
            raise RuntimeError(f"No verified unweighted mode for {name} ({stop})")
        seed, seed_value = height.seed_height(param, incumbent, verified, value, np.inf)
        if (seed is None or not np.array_equal(seed[:, :2], incumbent) or not np.all(seed[param.anchor, 2] == 0)
                or not np.all(np.isfinite(seed)) or not 0 < peak_height(seed) <= height.HEIGHT_LIMIT
                or not seed_value < value
                or not np.isclose(seed_value, report["lift_seed_objective"], rtol=1e-12, atol=0)):
            raise RuntimeError(f"Verified seed differs from the archived unweighted seed for {name}")

        stages = {row["stage"]: row for row in report["recovery"]}
        half, eighth = stages["h/2"], stages["h/8"]
        bounds = (half["height_bound"], eighth["height_bound"])
        if bounds != (report["peak_height"] / 2, report["peak_height"] / 8):
            raise ValueError(f"Archived recovery bounds are inconsistent for {name}")
        start = Start(incumbent, value, seed, seed_value, bounds)
        caps = WorkCaps(report["lift_evaluations"], half["evaluations"], eighth["evaluations"], zero_counts[name])
        proof = dict(instance=name, verified_modes=sum(mode.verified for mode in modes), curvature_stop=stop,
                     rayleigh=verified.rayleigh, finite_difference=verified.finite_difference,
                     seed_objective=seed_value, seed_peak_height=peak_height(seed), half_bound=bounds[0],
                     eighth_bound=bounds[1], checkpoint_cap=caps.checkpoint,
                     restored_cap=caps.lift - caps.checkpoint, half_cap=caps.half, eighth_cap=caps.eighth,
                     zero_cap=caps.zero)
        yield name, (model, start, caps, proof)


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_fixed(report, caps, trusted):
    phases = [report["checkpoint"], report["restored"], *report["recovery"]]
    limits = (caps.checkpoint, caps.lift - caps.checkpoint, caps.half, caps.eighth, caps.zero)
    if (report["checkpoint"]["weighted"] != trusted or report["status"] not in {"improved", "kept-incumbent"}
            or [row["stage"] for row in report["recovery"]] != ["h/2", "h/8", "zero"]
            or any(not 0 < phase["attempts"] <= cap for phase, cap in zip(phases, limits, strict=True))):
        raise RuntimeError("Incomplete fixed-work trial or breached evaluation cap")


def benchmark(output, *, timed):
    cases = dict(load_cases())
    output.mkdir(parents=True)
    positions = output / "positions"
    positions.mkdir()
    write_csv(output / "inputs.csv", [proof for _, _, _, proof in cases.values()])
    for name, (_, start, _, _) in cases.items():
        np.savez_compressed(positions / f"{name}-input.npz", incumbent=start.incumbent, seed=start.seed)

    trials, stages = [], []
    with (output / "reports.jsonl").open("x", encoding="utf-8") as traces:
        for row in trial_plan(timed):
            name, arm = row["instance"], row["arm"]
            model, start, caps, _ = cases[name]
            trusted = arm == ARMS[1]
            x, report, frames = run_arm(model, start, trusted=trusted, caps=None if timed else caps,
                                        window_s=row["escape_budget_s"] if timed else np.inf)
            if not timed:
                verify_fixed(report, caps, trusted)
            official = model.objective(x)
            violation = model.param.violation(x)
            if (violation != 0 or not np.isfinite(official) or official > start.incumbent_value
                    or report.get("retained_objective", start.incumbent_value) != official):
                raise RuntimeError(f"Invalid retained planar point for {name}/{arm}")
            label = f"{name}-{row['repeat']}-{arm}.npz"
            np.savez_compressed(positions / label, planar=x, **frames)
            runtime = report["runtime_s"]
            trials.append(dict(**row, status=report["status"], incumbent_objective=start.incumbent_value,
                               final_objective=official, gain_pct=100 * (start.incumbent_value - official)
                               / start.incumbent_value, violation=violation, cpu_s=report["cpu_s"],
                               runtime_s=runtime, on_time=runtime <= row["escape_budget_s"] if timed else None,
                               graph_trust_cpu_s=report.get("graph_trust_cpu_s"), positions_file=f"positions/{label}"))
            for phase in ("checkpoint", "restored"):
                details = report.get(phase, {})
                stages.append(stage_row(row, phase, details))
            stages.extend(stage_row(row, recovery["stage"], recovery) for recovery in report.get("recovery", []))
            traces.write(json.dumps(dict(**row, report=report), default=np.generic.item, allow_nan=False) + "\n")
            traces.flush()
            print(f"{name} {arm} {report['status']}  f={official:.12g}", flush=True)
    write_csv(output / "trials.csv", trials)
    write_csv(output / "stages.csv", stages)


def stage_row(trial, phase, details):
    return dict(instance=trial["instance"], repeat=trial["repeat"], arm=trial["arm"], stage=phase,
                objective=details.get("objective"), peak_height=details.get("peak_height", details.get("final_peak_height")),
                cap_height=details.get("height_bound", height.HEIGHT_LIMIT),
                evaluations=details.get("evaluations"), attempts=details.get("attempts"),
                cpu_s=details.get("cpu_s"), stop=details.get("stop"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fixed", "timed-plan", "timed"))
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.mode == "timed-plan":
        writer = csv.DictWriter(sys.stdout, fieldnames=PLAN_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(trial_plan(timed=True))
        return
    if args.output is None:
        parser.error("an output directory is required")
    benchmark(args.output, timed=args.mode == "timed")


if __name__ == "__main__":
    main()
