# Warm-up controls

The comparison starts from the reviewed initialization and changes the weight rule in the five-iteration LM warm-up on Huber instances. All three arms score their points with the full course Huber objective. Squared-loss instances follow the reviewed recipe directly.

| Arm | Warm-up rule | Course solver module |
| --- | --- | --- |
| Squared | Every edge has weight 1 | `gnc_v5_lbfgsb_combined_lifting` |
| Trusted squared | Each edge has the teammate ensemble's fixed graph trust weight | `gnc_v5_lbfgsb_trusted_warmup` |
| Huber | `min(1, delta / abs(residual))`, recomputed each iteration | `gnc_v5_lbfgsb_huber_warmup` |

The trusted-squared entry computes graph trust once inside the existing warm-up deadline. Both controls use ordinary GNC, graded LM, L-BFGS-B, and the reviewed lift and recovery routes.

## Fixed-work comparison

The harness runs B_1, C_1, and D_1 sequentially with both official budgets as profile labels. The 54 calls form three repetitions, with each arm occupying each position once for every instance and profile. The `plan` and `fixed` modes use the same schedule, and `--reverse` mirrors the order within each repetition.

Each instance and profile uses its archived reviewed GNC ladder across all three arms. The replay uses the rounded `mu` values from the offer tags and their observed iteration counts as caps. For `mu=1` it splits the offers between the ordinary inner round and the final pass at the reviewed three- and ten-iteration limits. The graded LM cap is the number of offers recorded within the archived graded LM call. [Reviewed diagnostic archive](../../docs/benchmarks/trust-initializer-5a6102d/stages.jsonl)

Each replay gets one total attempted LM linear-solve cap for spread, warm-up, all GNC rounds, and graded LM. The cap is four times the sum of the 30-iteration spread allowance, the five warm-up iterations, and the archived GNC and graded LM iteration caps. It is shared across the stages within an invocation and identical across arms and repetitions of a case. Every call to the LM linear solver uses an attempt, including nonfinite results and damping retries. A valid step from the last allowed solve can still be accepted. After exhaustion the remaining LM stages carry their latest point forward to the later stages.

Each planar L-BFGS-B call has 80 evaluations in the short profile or 400 in the long profile. The bounded 3D lift takes its cap from the reviewed first attempt. Each positive-height recovery call uses the smaller archived count from `h/2` and `h/8`. The long profile offers a repeat under the reviewed first-lift improvement gate, with the same caps as its first attempt. Both profiles keep the reviewed negative-mode and feasibility checks. All three arms use the same caps even when an optimizer converges early or a lift finds no descent.

The solver clock is frozen across every arm. The fixed comparison reports optimization trajectories and feasible objectives, with all elapsed fields set to zero.

Run from the repository root with the pinned dependencies and an available logical CPU.

```bash
set -euo pipefail
repo=$(pwd)
scratch=$(mktemp -d)
trial_python=${TRUST_TRIAL_PYTHON:-"$repo/.venv/bin/python"}
trial_cpu=${TRUST_TRIAL_CPU:-2}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg MPLCONFIGDIR="$scratch/matplotlib"

"$trial_python" -B -m unittest discover -s tests -v
"$trial_python" -B -m experiments.team_integration.benchmark_warmup_controls plan
"$trial_python" -B -m experiments.team_integration.benchmark_trust_early plan

out=$(mktemp -d "$repo/results/warmup-controls-fixed.XXXXXXXX")
taskset -c "$trial_cpu" "$trial_python" -B -m experiments.team_integration.benchmark_warmup_controls fixed --output "$out"

check=experiments/team_integration/check_equivalence.py
for arm in gnc_v5_lbfgsb_combined_lifting gnc_v5_lbfgsb_trusted_warmup gnc_v5_lbfgsb_huber_warmup; do
    taskset -c "$trial_cpu" "$trial_python" -B "$check" "$repo" --solver-module "$arm" --only A_1 > "$scratch/$arm.jsonl"
done
cmp "$scratch/gnc_v5_lbfgsb_combined_lifting.jsonl" "$scratch/gnc_v5_lbfgsb_trusted_warmup.jsonl"
cmp "$scratch/gnc_v5_lbfgsb_combined_lifting.jsonl" "$scratch/gnc_v5_lbfgsb_huber_warmup.jsonl"
```

`fixed-work.csv` gives the full-graph objective after each planar stage, the upstream incumbent, lifting gains, and feasibility as constraint violation. Its `repeat` and `order` fields identify the repetition and position. The CSV also records attempted LM solves, their cap, and whether that cap stopped an LM call. `work-caps.json` records the shared caps for each case. Each repetition has its own stage coordinates and scores in `geometry/`, along with the actual GNC ladder, offers and attempted solves per LM call, and evaluation counts for each lift and polish call.

The native official-budget comparison includes the three warm-up arms and both full early-trust variants. Its balanced trial order and separate course and stage commands are documented with the native experiment. [Native comparison](TRUST_EARLY.md#official-comparison-after-review)
