"""10 part probe: where the time goes in each arm, and what lifting does with it.

probe_run.py (fresh process, one thread) once per arm, instance and budget. Recorded: when GNC, the
LM polish (reviewed arm only) and the upstream end; the best upstream objective; when the first lift
starts; each lift's status and gain; the final objective. Not a score (one run, outside the course
runner): it explains the course part.

    python -B experiments/10-no-lm-polish/run.py --only probe
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.common import PUBLIC, folder, read_csv, write_csv  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARMS = ("reviewed", "no_lm")
INSTANCES = ("A_1", "B_1", "B_2", "B_3", "C_1", "C_2", "C_3", "D_1", "D_2", "D_3")
FIELDS = ("arm", "instance", "budget_s", "objective", "seconds", "gnc_end_s", "lm_end_s", "upstream_end_s",
          "upstream_best", "lift1_entry_s", "lift1_status", "lift1_gain_pct", "lift2_status", "lift2_gain_pct")


def probe(arm, name, budget):
    command = [sys.executable, "-B", str(HERE / "probe_run.py"), arm, str(PUBLIC / f"{name}.npz"), str(budget)]
    done = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    if done.returncode != 0:
        raise RuntimeError(f"probe failed: {arm} {name} {budget} s\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def measure(tables, instances, budgets):
    rows = []
    for name in instances:
        for budget in budgets:
            for arm in ARMS:
                result = probe(arm, name, budget)
                rows.append({f: "" if result.get(f) is None else result[f] for f in FIELDS})
                print(f"{name} {budget:4g}s {arm:<9} {result['objective']:.6e}  upstream ends "
                      f"{result['upstream_end_s']:.2f}s  lift1 {result['lift1_status']}", flush=True)
            write_csv(tables / "probe.csv", rows, FIELDS)


def fmt(value, spec):
    return "" if value in ("", None) else format(float(value), spec)


def summarize(tables):
    rows = read_csv(tables / "probe.csv")
    lines = ["| Instance | Budget | Arm | Upstream ends | Upstream best | Lift 1 starts | Lift 1 | Lift 2 | Final |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lift1 = f"{r['lift1_status']} {fmt(r['lift1_gain_pct'], '+.2f')}%" if r["lift1_gain_pct"] else r["lift1_status"]
        lift2 = f"{r['lift2_status']} {fmt(r['lift2_gain_pct'], '+.2f')}%" if r["lift2_gain_pct"] else r["lift2_status"]
        lines.append(f"| {r['instance']} | {float(r['budget_s']):g} s | {r['arm']} | {fmt(r['upstream_end_s'], '.2f')} s | "
                     f"{fmt(r['upstream_best'], '.4e')} | {fmt(r['lift1_entry_s'], '.2f')} | {lift1} | {lift2} | "
                     f"{fmt(r['objective'], '.4e')} |")
    (tables / "probe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instances", nargs="+", choices=INSTANCES, default=list(INSTANCES))
    parser.add_argument("--budgets", nargs="+", type=float, default=[5.0, 20.0])
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, _ = folder(__file__)
    if not args.plot_only:
        measure(tables, args.instances, args.budgets)
    summarize(tables)


if __name__ == "__main__":
    main()
