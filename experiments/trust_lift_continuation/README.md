# Trust and height continuation

Both arms start from the same saved planar incumbent and its first verified unweighted downhill height seed. The treatment minimizes the mean course loss with each edge multiplied by `sqrt(t_e)` for the first 20% of the initial 3D allowance. It computes `t_e` once using the graph-only ensemble. At the checkpoint, both arms restart L-BFGS-B from the best feasible point found in their first phase. Both rescore that point under the original course objective and use the 0.25 height bound through the second 3D phase. The control uses the original objective in both phases.

The recovery uses the reviewed unweighted `h/2`, `h/8`, and zero-height stages. The positive height bounds are the same for both arms and use `h` from the archived unweighted lift. The reviewed validation compares the resulting feasible planar candidate to the original incumbent under the full course objective. [Fixed-work results](../../docs/benchmarks/trust-lift-continuation-fixed/REPORT.md)

## Matched inputs and evaluation caps

The three incumbent files and the original-arm long-window repeat-1 rows are copied from `c2b8f39b96fee9ef3fa493550f0fc724a31e4802`. The source files are `experiments/trust_guided_lifting/incumbents/*.npz` and `docs/benchmarks/trust-guided-lifting-8edaea8/stages.jsonl`. The benchmark checks the saved feasible planar objectives and generates one seed per instance before running either arm. It uses the reviewed unweighted Hessian, centered finite-difference verification, and downhill backtracking, then checks the seed score against the archived row. The seed coordinates used in the fixed comparison are saved with the results.

The initial 3D and two positive-height evaluation caps come from those same long-window rows. The checkpoint uses the floor of 20% of the archived 3D count and the restored phase gets the rest. The zero-height caps use the attempted evaluations from the original 20-second `recover2d` rows in the earlier diagnostics, which used the same planar incumbents. Each cap includes trial evaluations during line searches. Normal convergence can end a stage before its cap. [Source of planar caps](../fused_edge_evaluation/measurements/diagnostics/stages.csv) · [Archived 3D rows](archived-long.jsonl)

## Execute the fixed-work comparison

Run from the repository root with the pinned dependencies and an available logical CPU. The fixed mode uses evaluation caps as stopping limits and records the CPU cost of the resulting work.

```bash
set -euo pipefail
trial_python=${TRUST_TRIAL_PYTHON:-"$PWD/.venv/bin/python"}
trial_cpu=${TRUST_TRIAL_CPU:-2}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d "$PWD/results/trust-lift-replay.XXXXXXXX")
"$trial_python" -B -m unittest discover -s tests -p test_trust_lift_continuation.py -v
taskset -c "$trial_cpu" "$trial_python" -B -m experiments.trust_lift_continuation.benchmark fixed "$out/fixed"
```

`inputs.csv` records the verified seed, curvature check, bounds, and caps for each case. `trials.csv` records final course scores, CPU time, and feasibility. `stages.csv` and `reports.jsonl` record unweighted objectives, peak heights, and actual evaluations. The initial phases also record optimizer value and gradient calls separately from the unweighted score at the transition.

## Prepared equal-time comparison

The timing plan gives each arm a fresh 10-second escape allowance from the shared inputs. Two repetitions reverse the order within each instance. The benchmark verifies and prepares the shared inputs before either arm starts its clock. Each clock includes arming the optimizers, graph trust, recovery, and final planar validation. The reviewed final-validation reserve and 65% initial 3D share apply after setup. Each arm has the same 20% checkpoint fraction and 80% restored fraction. When a phase converges early, the next major phase can start immediately with its own allocated time. Recovery retains the reviewed 20% and 40% cutoffs for the two positive-height stages within its allocation.

Graph trust is charged to the first 3D phase. A graph pass that misses the checkpoint skips the weighted solve. If the restarted point misses the unweighted scoring cutoff, the experiment falls back to the verified seed. Late scores cannot replace the saved planar incumbent. The timed mode uses the fixed recovery height bounds and the native time guards. The timing plan is ready for review. [Equal-time plan](../../docs/benchmarks/trust-lift-continuation-fixed/timed-plan.csv)

```bash
"$trial_python" -B -m experiments.trust_lift_continuation.benchmark timed-plan
# After review and approval to measure
taskset -c "$trial_cpu" "$trial_python" -B -m experiments.trust_lift_continuation.benchmark timed "$out/equal-time"
```
