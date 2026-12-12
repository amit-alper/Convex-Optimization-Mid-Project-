"""07 Generate: the synthetic instance suite for the scaling and conclusion milestones.

Writes every suite instance to results/validation/07-synthetic-data/instances/ (ignored by Git: regenerate
them with this part) and tracks a manifest with each instance's settings, graph size, wrong share,
objective at the true positions, and a SHA-256 of its arrays and meta (the .npz file bytes vary
with the zip timestamps, the content does not). Noise is multiplicative and wrong distances are
uniform on [0, 2R] (README: fingerprint and objective_level).

Suite (3 seeds each):
  A        n = 64 and 5000 (squared loss; 5000 checks the dense MDS route)
  B, C, D  n = 1500, 2500, 5000
  H<k>     square with k = 0, 1, 3, 5 round holes (total hole area 0.2), n = 2500, 5000

    python -B experiments/validation/07-synthetic-data/run.py --only generate              # about a minute
    python -B experiments/validation/07-synthetic-data/run.py --only generate --plot-only  # redraw the layouts
    python -B -c "import sys; sys.path.insert(0, 'course_package'); import problem; \
p = problem.load('results/validation/07-synthetic-data/instances/C-5000-s0.npz'); print(p.n, p.x_true.shape)"
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import (  # noqa: E402
    folder, layout_panel, read_csv, save, titled_figure, write_csv,
)

import numpy as np  # noqa: E402

import problem  # noqa: E402
from experiments.pipelines.synthetic import generate  # noqa: E402

SEEDS = (0, 1, 2)
SIZES = {"A": (64, 5000), "B": (1500, 2500, 5000), "C": (1500, 2500, 5000), "D": (1500, 2500, 5000)}
HOLES, HOLE_SIZES = (0, 1, 3, 5), (2500, 5000)
FIELDS = ("name", "family", "holes", "n", "seed", "noise_kind", "wrong_kind", "radius", "delta", "edges",
          "mean_degree", "min_degree", "wrong_share", "objective_at_truth", "seconds", "content_sha256")
LAYOUTS = ("B-1500-s0", "C-2500-s0", "D-1500-s0", "H0-5000-s0", "H1-5000-s0", "H3-5000-s0", "H5-5000-s0",
           "A-5000-s0")


def suite():
    """(name, family, n, seed, overrides) of every suite instance."""
    for family, sizes in SIZES.items():
        for n in sizes:
            for seed in SEEDS:
                yield f"{family}-{n}-s{seed}", family, n, seed, {}
    for k in HOLES:
        for n in HOLE_SIZES:
            for seed in SEEDS:
                yield f"H{k}-{n}-s{seed}", "H", n, seed, {"holes": k}


def content_hash(arrays, meta):
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    for key in sorted(arrays):
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(arrays[key]).tobytes())
    return digest.hexdigest()


def measure(instances):
    instances.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, family, n, seed, overrides in suite():
        start = perf_counter()
        made = generate(family, n, seed, **overrides)
        seconds = perf_counter() - start
        made.save(instances / f"{name}.npz")
        param = problem.Instance(made.arrays, made.meta)
        degree = np.bincount(param.edges.ravel(), minlength=n)[param.free]
        s = made.settings
        rows.append({"name": name, "family": family, "holes": overrides.get("holes", ""), "n": n, "seed": seed,
                     "noise_kind": s["noise_kind"], "wrong_kind": s["wrong_kind"], "radius": s["radius"],
                     "delta": param.delta, "edges": len(param.edges), "mean_degree": 2 * len(param.edges) / n,
                     "min_degree": int(degree.min()), "wrong_share": float(made.arrays["wrong"].mean()),
                     "objective_at_truth": param.objective(param.x_true), "seconds": seconds,
                     "content_sha256": content_hash(made.arrays, made.meta)})
        print(f"  {name}: {len(param.edges)} edges, R {s['radius']:.4f}, {seconds:.2f} s", flush=True)
    return rows


def plot(instances, figures):
    fig, axes = titled_figure(
        "07  Synthetic suite: true positions of one instance per family",
        "Process: experiments.pipelines.synthetic.generate, seed 0. Dots: sensors at their true positions; black: anchors. "
        "Wrong edges join true neighbors; only their measured distance is wrong, so they are not drawn.",
        ncols=4, nrows=2, size=(15, 9.4))
    for ax, name in zip(axes.ravel(), LAYOUTS):
        param = problem.load(instances / f"{name}.npz")
        layout_panel(ax, param, param.x_true, f"{name}  (n {param.n}, {len(param.edges)} edges)")
    save(fig, figures / "suite-layouts.png", top=0.9)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, figures = folder(__file__)
    instances = tables.parent / "instances"
    if not args.plot_only:
        write_csv(tables / "manifest.csv", measure(instances), FIELDS)
    rows = read_csv(tables / "manifest.csv")
    print(f"{len(rows)} instances; slowest generation {max(float(r['seconds']) for r in rows):.2f} s")
    if all((instances / f"{name}.npz").exists() for name in LAYOUTS):
        plot(instances, figures)
    else:
        print("instances missing: run without --plot-only to regenerate them")


if __name__ == "__main__":
    main()
