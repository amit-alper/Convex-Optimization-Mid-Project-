"""Run or verify the nine matched recovery trials, independently of the original lifting pilot."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy

import problem
from pipelines.paths import COURSE
from .benchmark import INPUTS
from .sequential_recovery import ARMS, LIFTED_SECONDS, POLISH_SECONDS, WINDOW, run_arm

SOURCE = Path(__file__).resolve().parents[2] / "docs/benchmarks/dimension-lifting-4d"
PLAN = [(name, ARMS[i:] + ARMS[:i]) for i, name in enumerate(("B_1", "C_1", "D_1"))]
THREAD_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs():
    manifest = dict(line.split()[::-1] for line in (SOURCE / "SHA256SUMS").read_text().splitlines())
    for filename, expected in manifest.items():
        if digest(SOURCE / filename) != expected:
            raise ValueError(f"Archived input checksum mismatch: {filename}")
    original = [json.loads(line) for line in (SOURCE / "trials.jsonl").read_text().splitlines()]
    hashes = json.loads((SOURCE / "environment.json").read_text())["inputs_sha256"]
    cases = {}
    for name, _ in PLAN:
        param = problem.load(COURSE / "public" / f"{name}.npz")
        path = INPUTS / f"{name}.npz"
        if digest(path) != hashes[name]:
            raise ValueError(f"Incumbent checksum mismatch: {name}")
        with np.load(path, allow_pickle=False) as saved:
            x, score = saved["x"], float(saved["objective"])
        if param.violation(x) != 0 or param.objective(x) != score:
            raise ValueError(f"Invalid incumbent: {name}")
        bounded = {}
        for dimension in (3, 4):
            with np.load(SOURCE / f"{name}-{dimension}d.npz", allow_pickle=False) as saved:
                bounded[dimension] = saved["bounded"]
            row = next(r for r in original if r["instance"] == name and r["dimensions"] == dimension)
            if param.objective(bounded[dimension]) != row["bounded_geometry"]["objective"]:
                raise ValueError(f"Bounded source score mismatch: {name}")
        cases[name] = param, bounded, x, score
    return cases, manifest


def verify_states(param, source, incumbent, report, states):
    def check(x, score, caps):
        np.testing.assert_allclose(param.objective(x), score, rtol=1e-12, atol=0.)
        assert np.isfinite(x).all() and param.violation(x[:, :2]) == 0.
        assert x.shape == (param.n, 2 + len(caps))
        assert np.all(x[param.anchor, 2:] == 0.) and np.all(np.abs(x[:, 2:]) <= caps)

    check(source, report["initial_objective"], [.25] * (source.shape[1] - 2))
    current = source
    if report["arm"] == "sequential":
        rot = report["rotation"]
        np.testing.assert_allclose(rot["before"], rot["after"], rtol=1e-12, atol=0)
        np.testing.assert_allclose(source[:, 2:] @ rot["matrix"], states["rotated"][:, 2:], atol=1e-15)
        np.testing.assert_array_equal(source[:, :2], states["rotated"][:, :2])
        current = states["rotated"]
        check(current, rot["after"], [.25, .25])
    for step in report["stages"]:
        label = step["stage"]
        np.testing.assert_allclose(param.objective(current), step["before"], rtol=1e-12, atol=0.)
        if step["seed_objective"] is None:
            continue
        seed, best = states[label+"-seed"], states[label+"-best"]
        np.testing.assert_array_equal(current[:, :2], seed[:, :2])
        if label.startswith("weak-"):
            np.testing.assert_array_equal(current[:, 2], seed[:, 2])
        if label == "drop-to-3d":
            np.testing.assert_array_equal(seed, current[:, :3])
        caps = step.get("height_caps", [])
        check(seed, step["seed_objective"], caps)
        check(best, step["objective"], caps)
        assert step["objective"] <= step["seed_objective"]
        current = best
    check(states["retained"], report["final_objective"], [])
    expected = param.objective(incumbent)
    if report["validation"] == "passed":
        expected = min(expected, report["stages"][-1]["objective"])
    assert report["final_objective"] == expected and report["violation"] == 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output
    cases, manifest = load_inputs()
    if args.command == "verify":
        records = [json.loads(line) for line in (output / "trials.jsonl").read_text().splitlines()]
        assert [(r["instance"], r["arm"]) for r in records] == [(n, a) for n, arms in PLAN for a in arms]
        for r in records:
            name, arm = r["instance"], r["arm"]
            param, points, x, _ = cases[name]
            with np.load(output / f"{name}-{arm}.npz", allow_pickle=False) as states:
                verify_states(param, points[3 if arm == "reference" else 4], x, r, states)
        print("Verified all nine recovery trajectories and official planar scores.")
        return

    affinity = sorted(os.sched_getaffinity(0))
    threads = {key: os.environ.get(key) for key in THREAD_KEYS}
    if len(affinity) != 1 or set(threads.values()) != {"1"}:
        parser.error("Pin one CPU and source the single-thread environment")
    output.mkdir(parents=True, exist_ok=False)
    env = dict(revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               platform=platform.platform(), cpu=affinity, threads=threads, plan=PLAN,
               source_hashes=manifest, wall_s=WINDOW, lifted_s=LIFTED_SECONDS, polish_s=POLISH_SECONDS)
    (output / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    with (output / "trials.jsonl").open("x") as stream:
        for name, arms in PLAN:
            param, points, x, score = cases[name]
            for arm in arms:
                source = points[3 if arm == "reference" else 4]
                report, states = run_arm(param, source, x, score, arm)
                report["instance"] = name
                np.savez_compressed(output / f"{name}-{arm}.npz", **states)
                stream.write(json.dumps(report) + "\n")
                stream.flush()
                verify_states(param, source, x, report, states)
                print(name, arm, report["final_objective"], report["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
