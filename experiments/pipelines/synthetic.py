"""Synthetic localization instances in the course format, with the true positions.

The measurement model is read off the public instances (experiments/validation/07-synthetic-data/README.md):

  sensors   uniform in a region of the unit box (square, strip, U, or square with round holes)
  edges     every pair closer than the radio range R (a disk graph); R is set to hit a mean degree
  correct   d = |l + noise|, l the true length; noise is multiplicative (sigma * l, the default:
            it fits the public instances better) or additive (sigma * R), kept for sensitivity checks
  wrong     with probability `wrong_rate` an edge's distance is replaced by uniform[0, 2R],
            independent of l ("uniform2R"; "uniformR" is a control that the data rule out)
  delta     R / 16 for the Huber loss
  anchors   nodes nearest to fixed spots (corners inset by 0.05, or the strip's middle line),
            plus random nodes
  x0        uniform in the box with the anchors in place, as in the course instances

Every free node gets at least `min_degree` neighbors and the graph is connected: low-degree or
disconnected nodes are moved to new random spots in the region until both hold.

Each instance stores x_true and the boolean edge mask `wrong` next to the course arrays, and a
"synthetic" entry in meta with the generator settings. problem.load reads these files unchanged.

    python -B -m experiments.pipelines.synthetic --family C --n 5000 --seed 0 --output results/C-5000.npz
"""

import argparse
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from experiments.pipelines.paths import COURSE

if str(COURSE) not in sys.path:
    sys.path.insert(0, str(COURSE))
from common.instances import save_npz  # noqa: E402


DELTA_PER_R = 1.0 / 16.0
CORNER_INSET = 0.05


@dataclass(frozen=True)
class Family:
    """Settings of one instance family; `degree` is the (low, high) range of the target mean degree."""
    region: str
    n: int
    degree: tuple
    anchor_spots: str             # "corners" or "midline"
    n_anchors: int
    noise: float                  # sigma: 0.03 means "3% noise"
    wrong_rate: float
    loss: str
    holes: int = 0                # for region "holes": number of round holes
    hole_area: float = 0.20       # total area of the holes, kept fixed so only their number changes
    min_degree: int = 3


FAMILIES = {
    "A": Family("square", 64, (12, 12), "corners", 4, 0.01, 0.0, "squared"),
    "B": Family("strip", 1500, (13, 16), "midline", 4, 0.03, 0.30, "huber"),
    "C": Family("u", 2500, (12, 17), "corners", 12, 0.03, 0.30, "huber"),
    "D": Family("square", 1500, (12, 17), "corners", 8, 0.03, 0.40, "huber"),
    "H": Family("holes", 5000, (12, 17), "corners", 12, 0.03, 0.30, "huber", holes=3),
}

NOISE_KINDS = ("additive", "multiplicative")
WRONG_KINDS = ("uniform2R", "uniformR")


# ---- regions: each maps an (k, 2) array of points to a boolean "inside" mask -----------------

def square_region(points):
    return np.ones(len(points), dtype=bool)


def strip_region(points, width=0.1):
    """Strip ten times longer than wide, along the middle line y = 0.5."""
    return np.abs(points[:, 1] - 0.5) < width / 2


def u_region(points, hole_x=(0.25, 0.75), hole_bottom=0.3):
    """Unit square minus a rectangular hole open at the top (fits the public C degree-range relation)."""
    x, y = points[:, 0], points[:, 1]
    return ~((x > hole_x[0]) & (x < hole_x[1]) & (y > hole_bottom))


def place_holes(count, total_area, rng, clearance=0.05, restarts=1_000, tries=200):
    """Centers (count, 2) and the common radius of non-overlapping round holes inside the box.

    Holes keep `clearance` from each other and from the box edge, so corridors stay between them.
    Placement is random and sequential; it starts over when a hole does not fit.
    """
    if count == 0:
        return np.zeros((0, 2)), 0.0
    radius = float(np.sqrt(total_area / (count * np.pi)))
    low, high = radius + clearance, 1.0 - radius - clearance
    for _ in range(restarts):
        centers = []
        for _ in range(tries):
            c = rng.uniform(low, high, 2)
            if all(np.linalg.norm(c - other) >= 2 * radius + clearance for other in centers):
                centers.append(c)
                if len(centers) == count:
                    return np.array(centers), radius
    raise ValueError(f"could not place {count} holes of total area {total_area}")


def holes_region(centers, radius):
    def inside(points):
        if len(centers) == 0:
            return np.ones(len(points), dtype=bool)
        gaps = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2)
        return np.all(gaps > radius, axis=1)
    return inside


def make_region(family, rng):
    """(inside function, description dict) of the family's region."""
    if family.region == "square":
        return square_region, {"region": "square"}
    if family.region == "strip":
        return strip_region, {"region": "strip", "width": 0.1}
    if family.region == "u":
        return u_region, {"region": "u", "hole_x": [0.25, 0.75], "hole_bottom": 0.3}
    if family.region == "holes":
        centers, radius = place_holes(family.holes, family.hole_area, rng)
        return holes_region(centers, radius), {"region": "holes", "hole_centers": centers.tolist(),
                                               "hole_radius": radius}
    raise ValueError(f"unknown region {family.region!r}")


def sample_points(inside, count, rng):
    """`count` points uniform in the region (rejection sampling in the unit box)."""
    found = []
    total = 0
    while total < count:
        batch = rng.random((max(4 * count, 64), 2))
        batch = batch[inside(batch)]
        found.append(batch)
        total += len(batch)
    return np.concatenate(found)[:count]


# ---- graph -----------------------------------------------------------------------------------

def disk_edges(points, radius):
    """Every pair closer than `radius`, as an (m, 2) int64 array with i < j, sorted."""
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray").astype(np.int64)
    pairs.sort(axis=1)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


def mean_degree(points, radius):
    """Mean number of neighbors closer than `radius` (without building the edge list)."""
    pairs = cKDTree(points).count_neighbors(cKDTree(points), radius) - len(points)
    return pairs / len(points)


def radius_for_degree(points, target, iterations=40):
    """Radio range whose disk graph has mean degree `target` (bisection)."""
    low, high = 0.0, 1.5
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        if mean_degree(points, middle) < target:
            low = middle
        else:
            high = middle
    return high


def node_degrees(n, edges):
    return np.bincount(edges.ravel(), minlength=n)


def repair(points, inside, radius, fixed, min_degree, rng, rounds=200):
    """Move free nodes with too few neighbors, or outside the largest component, to new random spots."""
    points = points.copy()
    n = len(points)
    for _ in range(rounds):
        edges = disk_edges(points, radius)
        low = node_degrees(n, edges) < min_degree
        graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
        _, labels = connected_components(graph, directed=False)
        stray = labels != np.argmax(np.bincount(labels))
        bad = (low | stray) & ~fixed
        if not bad.any():
            return points, edges
        points[bad] = sample_points(inside, int(bad.sum()), rng)
    raise RuntimeError("could not reach the minimum degree and connectivity")


def anchor_targets(family):
    """Spots the anchors are placed nearest to."""
    if family.anchor_spots == "midline":
        return np.column_stack([np.linspace(CORNER_INSET, 1 - CORNER_INSET, family.n_anchors),
                                np.full(family.n_anchors, 0.5)])
    lo, hi = CORNER_INSET, 1 - CORNER_INSET
    return np.array([[lo, lo], [hi, lo], [lo, hi], [hi, hi]])[:family.n_anchors]


def choose_anchors(points, family, rng):
    """Distinct node ids: nearest to each target spot, then random nodes up to n_anchors."""
    chosen = []
    for spot in anchor_targets(family):
        for k in np.argsort(np.linalg.norm(points - spot, axis=1)):
            if k not in chosen:
                chosen.append(int(k))
                break
    rest = np.setdiff1d(np.arange(len(points)), chosen)
    extra = rng.choice(rest, family.n_anchors - len(chosen), replace=False)
    return np.array(sorted(chosen + extra.tolist()), dtype=np.int64)


# ---- measurements ----------------------------------------------------------------------------

def measure(lengths, radius, sigma, wrong_rate, rng, noise_kind="multiplicative", wrong_kind="uniform2R"):
    """(measured distances, boolean mask of wrong edges) for true edge lengths."""
    if noise_kind == "additive":
        noisy = lengths + sigma * radius * rng.standard_normal(len(lengths))
    elif noise_kind == "multiplicative":
        noisy = lengths * (1 + sigma * rng.standard_normal(len(lengths)))
    else:
        raise ValueError(f"unknown noise kind {noise_kind!r}")
    wrong = rng.random(len(lengths)) < wrong_rate
    top = {"uniform2R": 2 * radius, "uniformR": radius}.get(wrong_kind)
    if top is None:
        raise ValueError(f"unknown wrong-distance kind {wrong_kind!r}")
    noisy[wrong] = rng.uniform(0, top, int(wrong.sum()))
    return np.abs(noisy), wrong


# ---- instances -------------------------------------------------------------------------------

@dataclass
class Synthetic:
    arrays: dict
    meta: dict
    settings: dict = field(default_factory=dict)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        save_npz(path, self.arrays, self.meta)


def generate(family="C", n=None, seed=0, *, degree=None, noise_kind="multiplicative",
             wrong_kind="uniform2R", **overrides):
    """One instance of a family. `n`, `degree` (target mean degree) and Family fields can be overridden.

    Without `degree`, the target mean degree is drawn uniformly from the family's range.
    """
    spec = FAMILIES[family] if isinstance(family, str) else family
    spec = replace(spec, **overrides)
    if n is not None:
        spec = replace(spec, n=int(n))
    rng = np.random.default_rng(seed)
    inside, region = make_region(spec, rng)
    if degree is None:
        degree = float(rng.uniform(*spec.degree))

    points = sample_points(inside, spec.n, rng)
    radius = radius_for_degree(points, degree)
    anchors = choose_anchors(points, spec, rng)
    fixed = np.zeros(spec.n, dtype=bool)
    fixed[anchors] = True
    points, edges = repair(points, inside, radius, fixed, spec.min_degree, rng)

    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    dist, wrong = measure(lengths, radius, spec.noise, spec.wrong_rate, rng, noise_kind, wrong_kind)
    x0 = rng.random((spec.n, 2))
    x0[anchors] = points[anchors]

    name = family if isinstance(family, str) else "custom"
    settings = {"family": name, "seed": int(seed), "radius": float(radius), "target_degree": degree,
                "noise_kind": noise_kind, "wrong_kind": wrong_kind, "noise": spec.noise,
                "wrong_rate": spec.wrong_rate, "anchor_spots": spec.anchor_spots, **region}
    meta = {"topic": "localization", "kind": name, "n": spec.n, "q": 2, "loss": spec.loss,
            "delta": DELTA_PER_R * radius if spec.loss == "huber" else 0.0, "synthetic": settings}
    arrays = {"edges": edges, "dist": dist, "anchor": anchors, "anchor_pos": points[anchors].copy(),
              "x0": x0, "x_true": points, "wrong": wrong}
    return Synthetic(arrays, meta, settings)


def twin(param, seed=0, *, noise_kind="multiplicative", wrong_kind="uniform2R"):
    """Synthetic instance of the same family, size and mean degree as a public instance `param`."""
    degree = 2 * len(param.edges) / param.n
    return generate(param.kind, param.n, seed, degree=degree, noise_kind=noise_kind, wrong_kind=wrong_kind)


def to_instance(synthetic):
    """The course's problem.Instance of a generated instance, without writing a file."""
    import problem
    return problem.Instance(synthetic.arrays, synthetic.meta)


# ---- position errors (need x_true) -------------------------------------------------------------

COLLINEAR_SPREAD = 0.1        # anchor_spread below this: the mirror image fits equally (core/features.py)


def mirror_across_anchor_line(x, anchor_pos):
    """Reflection of x across the least-squares line through the anchors."""
    center = anchor_pos.mean(axis=0)
    direction = np.linalg.svd(anchor_pos - center)[2][0]
    offset = x - center
    return center + 2 * (offset @ direction)[:, None] * direction - offset


def position_error(param, x, radius):
    """(RMS error / radius, share of nodes off by more than radius, mirrored) against param.x_true.

    With collinear anchors the mirror image across the anchor line fits every distance equally, so
    it is also compared and the smaller error counts (mirrored = True then).
    """
    singular = np.linalg.svd(param.anchor_pos - param.anchor_pos.mean(axis=0), compute_uv=False)
    candidates = {False: x}
    if len(singular) < 2 or singular[1] < COLLINEAR_SPREAD * singular[0]:
        candidates[True] = mirror_across_anchor_line(x, param.anchor_pos)
    errors = {k: np.linalg.norm(c - param.x_true, axis=1) / radius for k, c in candidates.items()}
    mirrored = min(errors, key=lambda k: np.mean(errors[k] ** 2))
    error = errors[mirrored]
    return float(np.sqrt(np.mean(error ** 2))), float(np.mean(error > 1)), mirrored


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=sorted(FAMILIES), default="C")
    parser.add_argument("--n", type=int, help="number of nodes (default: the family's)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--degree", type=float, help="target mean degree (default: drawn from the family range)")
    parser.add_argument("--holes", type=int, help="number of holes (family H)")
    parser.add_argument("--noise-kind", choices=NOISE_KINDS, default="multiplicative")
    parser.add_argument("--wrong-kind", choices=WRONG_KINDS, default="uniform2R")
    parser.add_argument("--output", required=True, help=".npz path")
    args = parser.parse_args(argv)
    overrides = {} if args.holes is None else {"holes": args.holes}
    instance = generate(args.family, args.n, args.seed, degree=args.degree, noise_kind=args.noise_kind,
                        wrong_kind=args.wrong_kind, **overrides)
    instance.save(args.output)
    s, m = instance.settings, instance.meta
    print(f"{args.output}: {m['kind']} n={m['n']} edges={len(instance.arrays['edges'])} "
          f"R={s['radius']:.4f} delta={m['delta']:.5f} wrong={instance.arrays['wrong'].mean():.3f}")


if __name__ == "__main__":
    main()
