"""Compare two evaluation runs of the same solvers: did running in parallel change the measurements?

Reads the benchmark CSVs of two runs by tag (resources-<tag>-*.csv, as run_cluster.sh and
run_cluster_array.sh write them) and, per instance, budget and solver (our solver and both baselines),
compares the median objective, wall time and peak memory of run B against run A:

- rel_diff: median_B / median_A - 1
- overlap:  the min-max ranges of the two runs' repeats overlap
- tie:      (objective only) the medians are equal by the course rule (within 0.01%, common/points.py)

    python -B evaluation/compare_runs.py SEQUENTIAL_TAG PARALLEL_TAG
    python -B evaluation/compare_runs.py wadi-05-32916625-20261212-173607 node-20261212-180000 --out cmp.csv

Prints a summary per metric and the largest differences, and writes the full table as CSV
(default: evaluation/results/compare-<A>-vs-<B>.csv).

How to read it: budget-bound solvers stop at a fixed fraction of the budget, so slowdown from
contention shows up mainly as a worse objective (fewer iterations), not as a longer wall time.
Wall time differs only for solvers that finish early (type A, a converged LM).
"""

import argparse
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot  # noqa: E402  (evaluation/plot.py: CSV reader and solver names)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "course_package"))
from common.points import TIE  # noqa: E402

TABLES = ROOT / "evaluation" / "results" / "tables"
METRICS = (("objective", "objective"), ("runtime_s", "wall time"), ("peak_memory_mb", "peak memory"))


def load(tables, tag):
    files = sorted(tables.glob(f"resources-{tag}-*.csv"))
    if not files:
        sys.exit(f"no resources-{tag}-*.csv in {tables}")
    groups = {}
    for r in plot.read_rows(files):
        if r["solver"] in plot.SOLVERS:
            groups.setdefault((r["instance"], r["run"], r["solver"]), []).append(r)
    return groups


def compare(a, b):
    rows = []
    for key in sorted(set(a) & set(b)):
        instance, run, solver = key
        row = dict(instance=instance, run=run, solver=solver, repeats_a=len(a[key]), repeats_b=len(b[key]))
        for metric, _ in METRICS:
            va, vb = [r[metric] for r in a[key]], [r[metric] for r in b[key]]
            ma, mb = statistics.median(va), statistics.median(vb)
            row[f"{metric}_a"], row[f"{metric}_b"] = ma, mb
            row[f"{metric}_rel_diff"] = mb / ma - 1 if ma else float("nan")
            row[f"{metric}_overlap"] = max(min(va), min(vb)) <= min(max(va), max(vb))
        row["objective_tie"] = abs(row["objective_b"] - row["objective_a"]) <= TIE * max(
            abs(row["objective_a"]), abs(row["objective_b"]))
        rows.append(row)
    return rows


def report(rows, a_tag, b_tag, only_a, only_b):
    print(f"A = {a_tag}\nB = {b_tag}\n{len(rows)} (instance, budget, solver) groups in both runs")
    if only_a or only_b:
        print(f"only in A: {len(only_a)}, only in B: {len(only_b)}")
    for metric, label in METRICS:
        diffs = [abs(r[f"{metric}_rel_diff"]) for r in rows]
        overlap = sum(r[f"{metric}_overlap"] for r in rows)
        line = (f"{label:12s} ranges overlap in {overlap}/{len(rows)};  |B/A - 1|: median {statistics.median(diffs):.2%},"
                f" max {max(diffs):.2%}")
        if metric == "objective":
            ties = sum(r["objective_tie"] for r in rows)
            better = sum(r["objective_b"] < r["objective_a"] and not r["objective_tie"] for r in rows)
            line += f";  course ties {ties}/{len(rows)}, B lower {better}, B higher {len(rows) - ties - better}"
        print(line)
    print("\nlargest objective differences (B/A - 1):")
    for r in sorted(rows, key=lambda r: -abs(r["objective_rel_diff"]))[:8]:
        name = plot.SOLVERS[r["solver"]][0]
        print(f"  {r['instance']:4s} {r['run']:5s} {name:28s} {r['objective_rel_diff']:+8.3%}"
              f"   wall time {r['runtime_s_rel_diff']:+7.2%}   memory {r['peak_memory_mb_rel_diff']:+7.2%}"
              f"{'' if r['objective_overlap'] else '   (ranges apart)'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", help="tag of the reference run (e.g. the sequential run_cluster.sh run)")
    parser.add_argument("b", help="tag of the run to check (e.g. the parallel run)")
    parser.add_argument("--tables", type=Path, default=TABLES, help="folder with the resources CSVs")
    parser.add_argument("--out", type=Path, help="CSV of every comparison")
    args = parser.parse_args()

    a, b = load(args.tables, args.a), load(args.tables, args.b)
    rows = compare(a, b)
    if not rows:
        sys.exit("the two runs have no (instance, budget, solver) in common")
    report(rows, args.a, args.b, set(a) - set(b), set(b) - set(a))
    out = args.out or args.tables.parent / f"compare-{args.a}-vs-{args.b}.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
