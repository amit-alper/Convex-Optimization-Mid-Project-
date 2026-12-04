# Edge trust during early continuation

The experiment asks whether the ordinary squared warm-up and early GNC undo gains from trust-aware initialization. Five arms share the reviewed solver recipe after GNC and use the same official objective throughout.

| Arm | Course entry file | Initialization | Warm-up and GNC |
| --- | --- | --- | --- |
| Reviewed | `gnc_v5_lbfgsb_combined_lifting.py` | Reviewed | Ordinary squared warm-up and ordinary GNC |
| Trusted squared warm-up | `gnc_v5_lbfgsb_trusted_warmup.py` | Reviewed | Trusted squared warm-up and ordinary GNC |
| Ordinary Huber warm-up | `gnc_v5_lbfgsb_huber_warmup.py` | Reviewed | Ordinary Huber warm-up and ordinary GNC |
| Early trust | `gnc_v5_lbfgsb_trust_early.py` | Reviewed | Trusted warm-up and fading-trust GNC |
| Early trust with initializer | `gnc_v5_lbfgsb_trust_early_with_initializer.py` | Trust-aware on planar Huber instances | Trusted warm-up and fading-trust GNC |

The trusted warm-up uses the original five-iteration squared-loss LM with fixed per-edge weights from the teammate graph-only ensemble. For ensemble score `s_e`, the existing weight is `t_e = 0.05 + 0.95 * (1 - s_e)^2`. The two full early-trust arms also multiply the original Geman–McClure IRLS weight by `t_e ** alpha` at a GNC round with actual parameter `mu > 1`, where `alpha = log(mu) / log(mu_initial)`. Here `mu_initial` is the adaptive continuation's first parameter for that run. Both passes at `mu = 1` use the original GNC weight rule, including when the scheduler jumps directly to 1 or starts there.

The trusted warm-up and original-start early-trust arms compute trust on entry to warm-up. The trust-initializer arm computes it inside initialization and reuses both the scores for masking and the weights for the subsequent stages. The scores and weights live within one solver call, and their cost counts against the existing upstream deadline. The original mask connectivity check, deadline cutoffs, graded-loss LM polish, L-BFGS-B, and lifting and recovery policies still apply. Squared-loss instances use the full reviewed recipe.

## Pre-review checks

Run from the repository root with the pinned dependencies. The controlled-clock checks compare geometry digests, official scores, tagged offers, and lifting reports. `--early-pilot` runs the six Huber cases on a synthetic clock.

```bash
set -euo pipefail
repo=$(pwd)
scratch=$(mktemp -d)
trial_python=${TRUST_TRIAL_PYTHON:-"$repo/.venv/bin/python"}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg MPLCONFIGDIR="$scratch/matplotlib"

"$trial_python" -B -m unittest discover -s tests -v
"$trial_python" -B -m experiments.team_integration.benchmark_trust_early plan
"$trial_python" -B -m experiments.team_integration.benchmark_trust_early plan --only A_1.npz

mkdir "$scratch/reviewed"
git archive 8d3c605 course_package solvers | tar -x -C "$scratch/reviewed"
check=experiments/team_integration/check_equivalence.py
"$trial_python" -B "$check" "$scratch/reviewed" > "$scratch/reviewed.jsonl"
"$trial_python" -B "$check" "$repo" > "$scratch/current.jsonl"
cmp "$scratch/reviewed.jsonl" "$scratch/current.jsonl"
"$trial_python" -B "$check" "$repo" --only A_1 > "$scratch/reviewed-a.jsonl"

for arm in gnc_v5_lbfgsb_trust_early gnc_v5_lbfgsb_trust_early_with_initializer; do
    "$trial_python" -B "$check" "$repo" --solver-module "$arm" --only A_1 > "$scratch/$arm-a.jsonl"
    cmp "$scratch/reviewed-a.jsonl" "$scratch/$arm-a.jsonl"
done

for arm in gnc_v5_lbfgsb_combined_lifting gnc_v5_lbfgsb_trust_early gnc_v5_lbfgsb_trust_early_with_initializer; do
    "$trial_python" -B "$check" "$repo" --solver-module "$arm" --early-pilot > "$scratch/$arm-pilot.jsonl"
done
```

## Official comparison after review

Run the timed passes after Codex 2 completes the review. Each pass schedules 150 sequential calls covering B_1, C_1, and D_1 at the official 5- and 20-second limits with seed 0. Each repetition covers every case. In each case all five arms run consecutively, and the five orders form a Latin square so each arm occupies each position exactly once. The `plan`, `course`, and `stages` modes share that schedule. `--reverse` mirrors each order and preserves its position balance.

Use one available logical CPU and a fresh output directory. A_1 can be included with `--only A_1.npz B_1.npz C_1.npz D_1.npz`, or checked on its own.

```bash
trial_cpu=2
out=$(mktemp -d "$repo/results/trust-early-pilot.XXXXXXXX")
"$trial_python" -B -m experiments.team_integration.benchmark_trust_early plan > "$out/plan.csv"
taskset -c "$trial_cpu" "$trial_python" -B -m experiments.team_integration.benchmark_trust_early course --output "$out"
taskset -c "$trial_cpu" "$trial_python" -B -m experiments.team_integration.benchmark_trust_early stages --output "$out"
```

The official scores, runtimes, and feasibility are in `course.csv`. Compare arms within the same `instance`, `run`, and `repeat`. Both CSVs give the execution position in `order`. The separate diagnostic pass writes `stages.csv` and one JSON and NPZ pair per arm, instance, budget, and repetition in `geometry/`. It captures coordinates at initialization, warm-up, each GNC round, each polish, the upstream handoff, lifting and recovery, and the returned solution. GNC frames include the actual `mu` and scheduled alpha. The harness scores snapshots after each solver call, using the full graph and a distinct label for lifted-distance objectives. Reading the JSON by `positions_key` locates the exact coordinates in the NPZ.

Compare the warm-up controls to the reviewed arm to isolate the warm-up rule. Compare trusted squared warm-up to full early trust with the reviewed start to isolate fading trust. Compare the two full early-trust arms through warm-up and GNC to see whether the trust-aware start's gains survive when both use the same trust schedule.

The [fixed-work warm-up controls](WARMUP_CONTROLS.md) isolate the warm-up weight rule with a common GNC ladder and lifting caps.
