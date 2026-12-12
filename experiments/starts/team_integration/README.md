# Trust-aware initialization trial

The trust initializer failed the pilot's reproducible-regression criterion and is disabled by default. [Archived pilot, raw results, and replay instructions](../../../docs/benchmarks/trust-initializer-5a6102d/REPORT.md)

The reviewed control is `solvers/final/combined_solver.py`. The initializer module uses the reviewed start by default. Use `run(..., trust_initializer=True)` or select `solvers/research/trust_initializer_trial.py` explicitly to run the archived treatment on planar Huber instances.

- **Nearly collinear anchors.** Use the reviewed anchor-spread threshold and hop-count MDS with the teammate edge mask. The mask must preserve the connected components of the original graph, including the paths between anchors. If it splits a component or keeps no edges, use the original hop-count start.
- **Other planar Huber instances.** Use graph-only trust weights for the harmonic springs, then run the reviewed spread step on the original measurement graph.
- **Squared loss and other dimensions.** Use the reviewed initializer directly.

Trust scoring, mask construction, and connectivity checks run inside the original upstream deadline. The existing deadline checks in hop-count MDS, harmonic initialization, and spread still apply. The original measurement graph and recipe steps carry through to scoring, warm-up, GNC, polish, and lifting. The original reserves, time shares, and lifting caps apply to both arms.

## Reproduce the pre-review checks

The six pass-through snapshots matched the pre-experiment checkout at `c24dd24` exactly. They compare final coordinate digests, tagged offers and scores, lifting diagnostics, and controlled-clock reads at both official budgets. With the initializer enabled, the two A_1 snapshots also matched exactly.

```bash
set -euo pipefail
repo=$(pwd)
scratch=$(mktemp -d)
trial_python=${TRUST_TRIAL_PYTHON:-"$repo/.venv/bin/python"}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg MPLCONFIGDIR="$scratch/matplotlib"

mkdir "$scratch/reviewed"
git archive c24dd24 course_package solvers | tar -x -C "$scratch/reviewed"
"$trial_python" -B experiments/starts/team_integration/check_equivalence.py "$scratch/reviewed" > "$scratch/reviewed.jsonl"
"$trial_python" -B experiments/starts/team_integration/check_equivalence.py "$repo" \
    --solver-module gnc_v5_lbfgsb_trust_initializer --pass-through > "$scratch/pass-through.jsonl"
cmp "$scratch/reviewed.jsonl" "$scratch/pass-through.jsonl"

"$trial_python" -B experiments/starts/team_integration/check_equivalence.py "$scratch/reviewed" --only A_1 > "$scratch/reviewed-a.jsonl"
"$trial_python" -B experiments/starts/team_integration/check_equivalence.py "$repo" \
    --solver-module gnc_v5_lbfgsb_trust_initializer --trust-initializer --only A_1 > "$scratch/trust-a.jsonl"
cmp "$scratch/reviewed-a.jsonl" "$scratch/trust-a.jsonl"

"$trial_python" -B -m unittest discover -s tests -v
"$trial_python" -B -m experiments.starts.team_integration.benchmark_initializer plan
"$trial_python" -B -m experiments.starts.team_integration.benchmark_initializer plan --reverse
```

## Run after independent merge review

Each pass runs 16 sequential trials, pairing the two arms on A_1, B_1, C_1, and D_1 at 5 and 20 seconds with the same seed. Set `trial_cpu` to a logical CPU available on the machine. Use `--reverse` and a fresh output file to repeat a pass with the trust arm first.

```bash
trial_cpu=2
taskset -c "$trial_cpu" "$trial_python" -B -m experiments.starts.team_integration.benchmark_initializer course \
    --output "$scratch/course.csv"
taskset -c "$trial_cpu" "$trial_python" -B -m experiments.starts.team_integration.benchmark_initializer stages \
    --output "$scratch/stages.csv"
```

`course.csv` uses the supplied runner and the normal solver entry points. It reports the official projected objective, deadline status, runtime, peak memory, and constraint violation of the raw return. Compare paired course objectives using the course's 0.01% tie tolerance.

`stages.csv` is a separate diagnostic pass at the same limits. It reports the selected initializer, the initial full-graph objective and when it was scored, graded objectives through warm-up, GNC, and polishing, the best upstream objective, and the retained objective and percentage gain of each lift. It also records the final score, runtime, and raw feasibility for the diagnostic run. Blank stage scores indicate a stage without an on-time graded offer or a lift without a scored incumbent. Use the course pass for the official outcome and the diagnostic pass to investigate where the objectives changed.
