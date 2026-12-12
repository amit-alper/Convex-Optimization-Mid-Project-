"""09 part choice: which start the arm keeps, and what the second start costs.

best_of_two.py as a probe (fresh process, one thread), once per Huber public instance and budget.
Recorded: the warmed objective of each start, when each start and its warm-up ended, whether trusted
MDS ran (or did not fit, or its guard gave up), the start kept, and the final objective and time.
Not a score (one run, outside the course runner): it explains the course part.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/starts/09-best-of-starts/run.py --only choice
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import PUBLIC, folder, read_csv, write_csv  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INSTANCES = ("B_1", "B_2", "B_3", "C_1", "C_2", "C_3", "D_1", "D_2", "D_3")
FIELDS = ("instance", "budget_s", "reviewed_f", "reviewed_end_s", "trusted_f", "trusted_end_s", "trusted_status",
          "choice", "objective", "seconds")


def probe(name, budget):
    command = [sys.executable, "-B", str(HERE / "best_of_two.py"), str(PUBLIC / f"{name}.npz"), str(budget)]
    done = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    if done.returncode != 0:
        raise RuntimeError(f"probe failed on {name} at {budget} s:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def measure(tables, instances, budgets):
    rows = []
    for name in instances:
        for budget in budgets:
            result = probe(name, budget)
            rows.append({f: "" if result.get(f) is None else result[f] for f in FIELDS})
            print(f"{name} {budget:4g}s  trusted MDS {result['trusted_status']:<20} keeps {result['choice']:<12}"
                  f"  {result['objective']:.6e}", flush=True)
            write_csv(tables / "choice.csv", rows, FIELDS)


def markdown(tables):
    rows = read_csv(tables / "choice.csv")
    lines = ["| Instance | Budget | Warmed: reviewed | Warmed: trusted MDS | Trusted MDS | Second start ended at | Kept |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        trusted = f"{float(r['trusted_f']):.4e} ({100 * (float(r['trusted_f']) / float(r['reviewed_f']) - 1):+.1f}%)" \
            if r["trusted_f"] else ""
        ended = f"{float(r['trusted_end_s']):.2f} s (first at {float(r['reviewed_end_s']):.2f} s)" if r["trusted_end_s"] else ""
        lines.append(f"| {r['instance']} | {float(r['budget_s']):g} s | {float(r['reviewed_f']):.4e} | {trusted} | "
                     f"{r['trusted_status']} | {ended} | {r['choice']} |")
    lines += ["", "Warmed: official objective after the reviewed squared warm-up; % against the reviewed start's. "
              "\"does not fit\": trusted MDS's time estimate exceeded half the time left, so it was skipped at no cost."]
    text = "\n".join(lines) + "\n"
    (tables / "choice.md").write_text(text, encoding="utf-8")
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instances", nargs="+", choices=INSTANCES, default=list(INSTANCES))
    parser.add_argument("--budgets", nargs="+", type=float, default=[5.0, 20.0])
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    _, tables, _ = folder(__file__)
    if not args.plot_only:
        measure(tables, args.instances, args.budgets)
    markdown(tables)


if __name__ == "__main__":
    main()
