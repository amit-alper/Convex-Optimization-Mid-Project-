"""Validate the primary matrix, select follow-ups, and publish analysis and figures."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import itertools
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent
ARMS = ("mds_pgd", "lm", "gnc_v5", "lbfgsb", "combined")
LABELS = {"mds_pgd": "MDS-MAP + PGD", "lm": "LM from x0", "gnc_v5": "Original GNC-v5",
          "lbfgsb": "GNC + L-BFGS-B", "combined": "Final combined"}
BUDGETS = {"short": 5, "long": 20}
FAMILIES = "ABCD"
INSTANCES = [f"{family}_{i}.npz" for family, i in itertools.product(FAMILIES, (1, 2, 3))]
TOLERANCE = 1e-4  # course_package/common/points.py


def read_csv(path, **options):
    with path.open(newline="") as f:
        return list(csv.DictReader(f, **options))


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        if rows:
            out = csv.DictWriter(f, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)


def manifest():
    return {row["solver"]: row for row in read_csv(ROOT / "solvers.tsv", delimiter="\t")}


def annotate(rows, sources):
    for position, row in enumerate(rows, 1):
        source = sources[row["solver"]]
        assert row["seed"] == "0" and row["git_dirty"] == "False", row
        assert row["git_commit"] == next(x["commit"] for x in sources.values() if x["arm"] == "combined"), row
        yield {**row, "arm": source["arm"], "arm_revision": source["commit"], "family": row["instance"][0],
               "execution_order": position}


def primary(require_complete=True):
    sources = manifest()
    results = []
    for i, (instance, budget) in enumerate(itertools.product(INSTANCES, BUDGETS)):
        path = ROOT / "primary" / f"{Path(instance).stem}-{budget}.csv"
        if not path.exists() and not require_complete:
            continue
        rows = list(annotate(read_csv(path), sources))
        expected = list(ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)])
        if not require_complete:
            expected = expected[:len(rows)]
        assert [r["arm"] for r in rows] == expected, (path, expected)
        assert all(r["instance"] == instance and r["run"] == budget and
                   float(r["budget_s"]) == BUDGETS[budget] for r in rows), path
        results.extend(rows)
    if require_complete:
        assert len(results) == 120
    return results


def score(row):
    value = row["objective"]
    return float(value) if row["status"] == "ok" and value else None


def comparison(candidate, control):
    x, y = score(candidate), score(control)
    if x is None and y is None:
        outcome = "both-invalid"
    elif x is None:
        outcome = "loss"
    elif y is None:
        outcome = "win"
    elif abs(x-y) <= TOLERANCE*max(abs(x), abs(y)):
        outcome = "tie"
    else:
        outcome = "win" if x < y else "loss"
    gain = 100 * (y - x) / y if x is not None and y not in (None, 0.) else None
    return {
        "instance": candidate["instance"], "family": candidate["family"], "run": candidate["run"],
        "budget_s": candidate["budget_s"], "method": candidate["arm"], "control": control["arm"],
        "method_objective": x, "control_objective": y, "relative_improvement_pct": gain, "outcome": outcome,
        "method_runtime_s": candidate["runtime_s"], "control_runtime_s": control["runtime_s"],
        "method_peak_rss_mib": candidate["peak_memory_mb"], "control_peak_rss_mib": control["peak_memory_mb"],
    }


def group(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def primary_comparisons(rows):
    rows_by_case = group(rows, ("instance", "run"))
    for case in rows_by_case.values():
        by_arm = {r["arm"]: r for r in case}
        if len(by_arm) == len(ARMS):
            for control, method in itertools.combinations(ARMS, 2):
                yield comparison(by_arm[method], by_arm[control])


def follow_up_targets(comparisons):
    for row in comparisons:
        if row["method"] == "combined" and row["outcome"] == "loss":
            yield {**row, "selection_reason": "primary material loss or invalid release score"}


def read_followups(targets):
    results = []
    sources = manifest()
    for target in targets:
        stem = Path(target["instance"]).stem
        budget, control = target["run"], target["control"]
        for phase, order in (("control-first", [control, "combined"]), ("release-first", ["combined", control])):
            path = ROOT / "followup" / f"{stem}-{budget}-{control}-{phase}.csv"
            pair = list(annotate(read_csv(path), sources))
            assert [r["arm"] for r in pair] == order, path
            assert all(r["instance"] == target["instance"] and r["run"] == budget for r in pair), path
            results.extend({**row, "control": control, "order_label": phase} for row in pair)
    return results


def summary_comparisons(rows, keys):
    for identity, cases in group(rows, keys).items():
        count = Counter(p["outcome"] for p in cases)
        gains = [p["relative_improvement_pct"] for p in cases if p["relative_improvement_pct"] is not None]
        yield {**dict(zip(keys, identity)), "pairs": len(cases), "wins": count["win"], "ties": count["tie"],
               "losses": count["loss"], "both_invalid": count["both-invalid"], "finite_pairs": len(gains),
               "median_improvement_pct": statistics.median(gains) if gains else None,
               "mean_improvement_pct": statistics.mean(gains) if gains else None,
               "min_improvement_pct": min(gains) if gains else None,
               "max_improvement_pct": max(gains) if gains else None}


def summary_resources(rows, keys):
    for identity, cases in group(rows, keys).items():
        count = Counter(p["status"] for p in cases)
        values = {}
        for csv_key, label in (("runtime_s", "wall_s"), ("peak_memory_mb", "peak_rss_mib")):
            samples = [float(p[csv_key]) for p in cases if p["status"] == "ok" and p[csv_key]]
            ops = (("min", min), ("median", statistics.median), ("max", max))
            values.update({f"{label}_{name}": op(samples) if samples else None for name, op in ops})
        yield {**dict(zip(keys, identity)), "runs": len(cases), "official_valid": count["ok"],
               "official_not_valid": len(cases)-count["ok"], **values}


def percent(value, places=3):
    return "—" if value is None else f"{value:+.{places}f}%"


def wtl(data):
    return " / ".join(str(data[key]) for key in ("wins", "ties", "losses"))


def make_report(rows, budget_pairs, family_pairs, resources, targets, followup_pairs):
    primary_valid = sum(r["status"] == "ok" for r in rows)
    release_counts = {r["run"]: r for r in resources if r["arm"] == "combined"}
    sections = ["# Final public benchmark", "",
                "The frozen combined solver at `4944b15` ran alongside four controls on all 12 public instances at 5 and 20 seconds. "
                "The course runner executed each solver in a fresh child process with seed 0 and no stage or trajectory probes. "
                f"**{primary_valid}/{len(rows)} primary calls produced valid official scores.** "
                "Runs were sequential on one pinned logical CPU, with one math-library thread and rotating arm order.", "",
                "[Per-instance objectives, runtime and peak RSS](per-instance.csv) · [Primary raw CSV](official.csv) · "
                "[Manifest](manifest.json) · [Verified imports](preflight/imports-gnc_v5.json)", "",
                "## Objective results", "",
                "Positive relative improvement means a lower loss for the final solver. For each valid pair the value is "
                "100 × (control objective − final objective) / control objective. The summary uses the median across cases with two valid scores. "
                "Wins, ties and losses apply the course’s 0.01% relative tolerance. Primary counts exclude follow-ups.", "",
                "| Control | 5 s W / T / L | 5 s median gain | 20 s W / T / L | 20 s median gain |",
                "|:--|--:|--:|--:|--:|"]
    for arm in ARMS[:-1]:
        data = [next(r for r in budget_pairs if r["run"] == budget and r["method"] == "combined"
                     and r["control"] == arm) for budget in BUDGETS]
        cells = [f"{wtl(r)} | {percent(r['median_improvement_pct'])}" for r in data]
        sections.append(f"| {LABELS[arm]} | " + " | ".join(cells) + " |")

    sections += ["", "### By instance family", "",
                 "The table compares the final solver with the same-revision L-BFGS-B-only control. "
                 "The family CSV covers all pairs and includes the number of valid comparisons, median and range.", "",
                 "| Family | 5 s W / T / L | 5 s median gain | 20 s W / T / L | 20 s median gain |",
                 "|:--|--:|--:|--:|--:|"]
    for family in FAMILIES:
        data = [next(r for r in family_pairs if r["run"] == budget and r["method"] == "combined" and
                     r["control"] == "lbfgsb" and r["family"] == family) for budget in BUDGETS]
        cells = [f"{wtl(r)} | {percent(r['median_improvement_pct'])}" for r in data]
        sections.append(f"| {family} | " + " | ".join(cells) + " |")
    sections += ["", "[All pairwise results by budget](pairwise-by-budget.csv) · "
                 "[All pairwise results by family](pairwise-by-family.csv) · "
                 "[Per-instance comparison data](pairwise-primary.csv)", "",
                 "## Runtime and memory", "",
                 "Median wall time and sampled peak resident memory are calculated over valid primary runs. "
                 "The course runner times the solver call and grades the projected return.", "",
                 "| Solver | 5 s median wall | 5 s median MiB | 20 s median wall | 20 s median MiB |",
                 "|:--|--:|--:|--:|--:|"]
    for arm in ARMS:
        data = [next(r for r in resources if r["run"] == run and r["arm"] == arm) for run in BUDGETS]
        cells = []
        for r in data:
            wall = f"{r['wall_s_median']:.3f} s" if r["wall_s_median"] is not None else "—"
            rss = f"{r['peak_rss_mib_median']:.1f}" if r["peak_rss_mib_median"] is not None else "—"
            cells.append(f"{wall} | {rss}")
        sections.append(f"| {LABELS[arm]} | " + " | ".join(cells) + " |")
    maxima = " and ".join(f"{release_counts[b]['wall_s_max']:.3f} s at {limit} s"
                           for b, limit in BUDGETS.items() if release_counts[b]["wall_s_max"] is not None)
    sections += ["", f"The final solver’s longest valid primary calls were {maxima}. "
                 "The earlier hardening audit supplies raw feasibility, internal-deadline, and stage-execution checks.", "",
                 "[Resource summaries by budget](resources-by-budget.csv) · "
                 "[Resource summaries by family](resources-by-family.csv) · "
                 "[Earlier hardening audit](references/hardening-stage-summary.txt)", "",
                 "## Targeted follow-ups", ""]
    if targets:
        sections += ["Every primary loss by the final solver triggered two additional comparisons with that control, "
                     "one in each order. Primary rows and counts remain the original measurements.", "",
                     "| Instance and budget | Control | Primary gain | Follow-up gains |",
                     "|:--|:--|--:|--:|"]
        for p in targets:
            matching = [r for r in followup_pairs if (r["instance"], r["run"],r["control"]) ==
                        (p["instance"],p["run"],p["control"])]
            cells = ", ".join(f"{percent(r['relative_improvement_pct'])} ({r['outcome']})" for r in matching)
            sections.append(f"| {Path(p['instance']).stem}, {float(p['budget_s']):g} s | {LABELS[p['control']]} "
                            f"| {percent(p['relative_improvement_pct'])} | {cells} |")
        sections += ["", "[Follow-up measurements](followup-runs.csv) · "
                     "[Follow-up comparisons](followup-comparisons.csv)", ""]
    else:
        sections += ["The final solver had no primary losses under the course tolerance. No near-tie required a repeat "
                     "for a presentation claim. The suite ends with the primary matrix.", ""]

    sections += ["## What the component experiments established", "",
                 "- **Original control and polishing.** The archived team baseline runs provide historical context. "
                 "The matched L-BFGS-B experiment reused the planar handoff and equal polishing windows. "
                 "[Course baseline history](references/course-baselines.md) · [Polishing](references/lbfgsb-polish.md)",
                 "- **Lift and recovery.** Negative curvature and descent in 3D established a viable escape. "
                 "Abrupt and gradual recovery shared the same lift. Gradual recovery won all six recovery-only pairs "
                 "and all three pairs that charged both arms for preparing the lift. The 5-second shared-incumbent "
                 "study and the rotating allocation study support the short escape policy. "
                 "[Dimension lifting](references/dimension-lifting.md) · [Continuation](references/height-continuation.md) · "
                 "[Short lift](references/short-lifting-fused.md) · [Allocation](references/short-allocation.md)",
                 "- **Repeat and compute.** The shared first-lift experiment found material second-attempt gains in "
                 "20 of 27 Huber pairs. The audited release ran six second attempts in its primary pass, including five "
                 "improvements. Fixed-work fusion established identical evaluations and lower per-evaluation CPU time. "
                 "The release uses fused planar evaluation for the 5-second Huber route and separate evaluation at 20 seconds. "
                 "[Repeat lifting](references/repeated-lifting.md) · [Fused evaluation](references/fused-edge.md)", "",
                 "The fresh matrix compares complete timed pipelines. It uses a new incumbent per solve. "
                 "The 5-second final-vs-L-BFGS-B contrast includes both the escape reservation and fusion. "
                 "The 20-second contrast includes the first lift and the gated repeat. The archived matched experiments "
                 "isolate work or share an incumbent to support component-level claims.", "",
                 "## Presentation files", "",
                 "- [Per-instance objective improvement](plots/objective-improvement.pdf) · [PNG](plots/objective-improvement.png)",
                 "- [Win/tie/loss outcomes](plots/course-outcomes.pdf) · [PNG](plots/course-outcomes.png)",
                 "- [Solver time and memory](plots/runtime-memory.pdf) · [PNG](plots/runtime-memory.png)", "",
                 "[Reproduce the run](run_benchmark.sh) · [Analysis script](analyze.py) · "
                 "[Reference provenance](references/INDEX.md)", ""]
    (ROOT / "REPORT.md").write_text("\n".join(sections), encoding="utf-8")


def publish():
    from plots import make_plots
    import hashlib
    import subprocess
    import os

    rows = primary()
    comparisons = list(primary_comparisons(rows))
    targets = list(follow_up_targets(comparisons))
    followups = read_followups(targets)
    followup_pairs = []
    for key, pair in group(followups, ("instance", "run", "control", "order_label")).items():
        by_arm = {r["arm"]: r for r in pair}
        followup_pairs.append({**comparison(by_arm["combined"], by_arm[key[2]]), "order_label": key[3]})

    budget_pairs = list(summary_comparisons(comparisons, ("run", "budget_s", "method", "control")))
    family_pairs = list(summary_comparisons(comparisons, ("run", "budget_s", "family", "method", "control")))
    resources = list(summary_resources(rows, ("run", "budget_s", "arm")))
    family_resources = list(summary_resources(rows, ("run", "budget_s", "family", "arm")))
    first_fields = list(rows[0])[:-4]
    write_csv(ROOT / "official.csv", [{k: r[k] for k in first_fields} for r in rows])
    write_csv(ROOT / "per-instance.csv", rows)
    write_csv(ROOT / "pairwise-primary.csv", comparisons)
    write_csv(ROOT / "pairwise-by-budget.csv", budget_pairs)
    write_csv(ROOT / "pairwise-by-family.csv", family_pairs)
    write_csv(ROOT / "resources-by-budget.csv", resources)
    write_csv(ROOT / "resources-by-family.csv", family_resources)
    if followups:
        write_csv(ROOT / "followup-runs.csv", followups)
        write_csv(ROOT / "followup-comparisons.csv", followup_pairs)
    make_plots(ROOT / "plots", rows, comparisons, budget_pairs, ARMS, LABELS, BUDGETS, INSTANCES)
    make_report(rows, budget_pairs, family_pairs, resources, targets, followup_pairs)

    checks = {}
    for arm, tree in zip(("release", "original"), ("release", "original")):
        directory = Path((ROOT/"worktrees-location.txt").read_text().strip()) / tree
        checks[arm] = subprocess.check_output(["git", "-C", str(directory), "status", "--porcelain"], text=True)
        assert checks[arm] == "", (arm, checks[arm])
    data = dict(
        published_utc=datetime.now(timezone.utc).isoformat(),
        benchmark_checkout=manifest()[next(p for p,v in manifest().items() if v["arm"]=="combined")]["commit"],
        solver_files=list(manifest().values()), worktrees_clean={k:not v for k,v in checks.items()},
        course_hashes="preflight/course-release.json",
        environment=json.loads((ROOT/"preflight/environment.json").read_text()),
        import_verification=[f"preflight/imports-{arm}.json" for arm in ARMS],
        public_instances=INSTANCES, budgets_s=BUDGETS, seed=0,
        runner="course_package/common/runner.py via pipelines.benchmark",
        timing="Uninstrumented solver(param, max_time) calls. Course projection and score occur after timing.",
        peak_memory="Official runner's sampled process RSS in MiB (field peak_memory_mb on Linux).",
        case_order="Filename ascending, then short and long, with arm order rotated by zero-based case index.",
        base_arm_order=ARMS, primary_count=len(rows), followup_count=len(followups),
        tie_relative_tolerance=TOLERANCE,
        followup_policy=("Two independent runs in opposite arm order for each primary release loss. "
                         "Near ties are retained with their primary classification and only warrant follow-up "
                         "when a presentation claim depends on the outcome."),
        followup_targets=targets, benchmark_command="bash run_benchmark.sh primary",
        target_command="bash run_benchmark.sh followup INSTANCE.npz {short,long} CONTROL",
        publish_command=f"MPLBACKEND=Agg MPLCONFIGDIR=.matplotlib {os.environ.get('BENCHMARK_PYTHON', 'python')} -B analyze.py publish",
    )
    (ROOT/"manifest.json").write_text(json.dumps(data,indent=2)+"\n", encoding="utf-8")
    allowed = [f for f in ROOT.rglob("*") if f.is_file() and
               f.name != "SHA256SUMS" and not any(p.startswith(".") for p in f.relative_to(ROOT).parts)]
    hashes = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}" for f in sorted(allowed)]
    (ROOT/"SHA256SUMS").write_text("\n".join(hashes)+"\n", encoding="utf-8")


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv)>1 else "progress"
    if action == "targets":
        for row in follow_up_targets(primary_comparisons(primary())):
            print(row["instance"], row["run"], row["control"], sep="\t")
    elif action == "publish":
        publish()
    elif action == "progress":
        rows = primary(require_complete=False)
        print(f"{len(rows)}/120 primary calls, {sum(r['status']=='ok' for r in rows)} valid to date")
        for case in follow_up_targets(primary_comparisons(rows)):
            print(case["instance"], case["run"], case["control"], percent(case["relative_improvement_pct"]))
    else:
        raise SystemExit(f"unknown action {action}")
