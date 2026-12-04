# Official early-trust benchmark

The 150-trial course pass ran at `f8232d35560cede7387d3bff8cb81e36ed5b6658` with seed 0 and one numerical-library thread on logical CPU 2. All five arms occupied each execution position once per instance and budget. The result CSV matches the scheduled sequence exactly. [Raw course results](course.csv) · [Execution plan](plan.csv) · [Environment](environment.txt)

Trusted squared warm-up had the largest median paired gain against the reviewed solver, while ordinary Huber warm-up won more often. Fading trust reduced performance overall relative to trusted warm-up alone. The trust-aware start recovered some of that loss on B_1 and D_1, and it worsened the result on C_1.

## Final objectives and variability

Each cell reports the median and full range of five official scores in units of 10⁻⁶. Lower is better. On D_1 at 20 seconds, each arm produced the same score in all five repetitions. The reviewed B_1 arm at 20 seconds showed the widest relative range in the table. [Per-case objective and runtime data](per-case.csv)

| Instance | Budget | Reviewed | Trusted squared | Ordinary Huber | Early trust | Early trust with trust-aware start |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B_1 | 5 s | 3.641148 [3.618547, 3.652789] | 3.602507 [3.594590, 3.607789] | 3.619219 [3.604643, 3.626118] | 3.622132 [3.612936, 3.625903] | 3.608282 [3.598734, 3.623188] |
| B_1 | 20 s | 3.617891 [3.595828, 3.669729] | 3.580624 [3.571084, 3.599108] | 3.611039 [3.602144, 3.616895] | 3.668868 [3.655497, 3.678981] | 3.606420 [3.588345, 3.616713] |
| C_1 | 5 s | 12.697757 [12.674760, 12.708784] | 12.654785 [12.637488, 12.666087] | 12.692458 [12.665786, 12.727162] | 12.646308 [12.630220, 12.659420] | 12.690871 [12.661562, 12.711119] |
| C_1 | 20 s | 12.626542 [12.614891, 12.626542] | 12.673094 [12.670798, 12.678730] | 12.664405 [12.647868, 12.674496] | 12.669026 [12.667808, 12.669118] | 12.722237 [12.715049, 12.753630] |
| D_1 | 5 s | 42.798565 [42.753213, 42.813868] | 42.752050 [42.730277, 42.843314] | 42.730282 [42.675376, 42.733515] | 42.868591 [42.834654, 42.930409] | 42.860976 [42.848298, 42.949681] |
| D_1 | 20 s | 42.654876 [42.654876, 42.654876] | 42.708769 [42.708769, 42.708769] | 42.633883 [42.633883, 42.633883] | 42.788061 [42.788061, 42.788061] | 42.728583 [42.728583, 42.728583] |

## Paired outcomes

Pairs match the same instance, budget, and repetition. Win, tie, and loss counts use the course's 0.01% relative tie tolerance. The paired percentage is 100 times the objective reduction divided by the control objective. The table reports the median of those paired percentages. Positive gain means a lower objective. [Matched trials](paired-trials.csv) · [Paired summaries by instance and budget](paired-summary.csv)

| Candidate | Control | 5 s W/T/L | 5 s gain | 20 s W/T/L | 20 s gain | Overall W/T/L | Overall gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trusted squared | Reviewed | 13/0/2 | +0.418% | 5/0/10 | −0.126% | 18/0/12 | +0.139% |
| Ordinary Huber | Reviewed | 12/0/3 | +0.182% | 8/0/7 | +0.049% | 20/0/10 | +0.049% |
| Early trust | Reviewed | 10/0/5 | +0.155% | 1/0/14 | −0.336% | 11/0/19 | −0.287% |
| Early trust with trust-aware start | Reviewed | 8/0/7 | +0.062% | 3/0/12 | −0.173% | 11/0/19 | −0.150% |
| Trusted squared | Ordinary Huber | 9/2/4 | +0.233% | 6/0/9 | −0.065% | 15/2/13 | +0.004% |
| Early trust | Trusted squared | 3/0/12 | −0.193% | 5/0/10 | −0.186% | 8/0/22 | −0.186% |
| Early trust with trust-aware start | Early trust | 7/1/7 | +0.007% | 10/0/5 | +0.139% | 17/1/12 | +0.112% |

- **Trusted squared versus ordinary Huber.** Trusted squared won all ten B_1 pairs against Huber, and Huber took nine of ten on D_1 with the remaining pair tied. The advantage on C_1 changed direction with the budget. Their overall paired median difference was within the course tie tolerance.
- **Fading trust.** With the reviewed start, fading lost all 20 B_1 and D_1 pairs against trusted squared warm-up alone. Its gains came on C_1, including five wins at 20 seconds with a median gain of 0.032%. The reviewed solver still won all five C_1 20-second trials against every experimental arm.
- **Trust-aware initialization with fading.** The trust-aware start improved the full early-trust arm in all five B_1 and D_1 pairs at 20 seconds. On B_1 it recovered a 1.702% median gain over the original start, while the trusted-squared-only arm still had the best median objective. The trust-aware start lost all ten C_1 pairs against original-start early trust. Both full early-trust arms recorded 11 wins against the reviewed solver.

## Runtime, feasibility, and deadline compliance

The times below are seconds, with the median and full range across the 15 official calls per arm and budget. All 150 returns had zero raw constraint violation, valid scores, and on-time returns. The slowest 5-second call used 4.227 seconds, leaving 0.773 seconds of headroom. The slowest 20-second call used 16.981 seconds, leaving 3.019 seconds. [Runtime and feasibility summaries](resources.csv) · [Course log](course.log)

| Arm | 5 s median [min, max] | 20 s median [min, max] |
| --- | ---: | ---: |
| Reviewed | 4.224 [4.075, 4.226] | 16.979 [10.450, 16.980] |
| Trusted squared | 4.224 [4.092, 4.225] | 16.349 [12.016, 16.981] |
| Ordinary Huber | 4.216 [4.036, 4.226] | 16.979 [10.888, 16.981] |
| Early trust | 4.225 [4.224, 4.227] | 16.979 [12.074, 16.981] |
| Early trust with trust-aware start | 4.223 [4.045, 4.226] | 16.978 [13.114, 16.981] |

## Targeted B_1 diagnostic at 20 seconds

The original-start fading arm lost all five official pairs against trusted squared warm-up on this case, with a 2.479% median decline. The focused diagnostic ran those two arms and the trust-aware-start arm once each, in their order from repetition 3. [Stage scores](diagnostic/stages.csv) · [GNC and lifting traces](diagnostic/stages.jsonl)

The original-start arms entered GNC with identical warm-up scores and ran the same `mu` ladder, with 21 passes and 70 accepted LM steps apiece. Fading gave a 6.30% lower course objective after its first GNC round. The gap reversed in round 8 at `mu ≈ 40.52`. Fading finished GNC 1.77% behind, entered lifting 1.78% behind, and retained a higher final objective after both arms attempted a second lift. The trace locates the persistent gap in GNC under a matched ladder and accepted-step count.

The trust-aware start entered GNC with a higher score than the other two arms. It passed the original-start fading arm by the end of GNC and gained 2.456% in its first lift compared with 1.570% for original-start fading. It improved again on its second lift and finished between the other two arms. The three instrumented calls returned feasible solutions by the 20-second deadline and are recorded separately from the 150 official trials.

| Arm | Initialization | Warm-up | GNC output | Pre-lift incumbent | First lift | Final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trusted squared | 12.828136 | 4.354989 | 3.905092 | 3.670112 | 3.606676 | 3.594153 |
| Early trust | 12.828136 | 4.354989 | 3.974395 | 3.735617 | 3.676950 | 3.676950 |
| Early trust with trust-aware start | 11.320440 | 4.486023 | 3.935840 | 3.715061 | 3.623831 | 3.611974 |

Objectives in this table use the same 10⁻⁶ units as the official results.

## Reproduce the benchmark and summaries

Run from the archive checkout with the pinned Python dependencies. Choose an available logical CPU. The detached worktree runs the harness and solvers from the measured revision. The summary script also accepts the archived `course.csv` and `plan.csv` as input.

```bash
set -euo pipefail
repo=$(pwd)
archive="$repo/docs/benchmarks/trust-early-f8232d3"
scratch=$(mktemp -d)
trial_python=${TRUST_TRIAL_PYTHON:-"$repo/.venv/bin/python"}
trial_cpu=${TRUST_TRIAL_CPU:-2}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

(cd "$archive" && sha256sum -c SHA256SUMS)
"$trial_python" -B "$archive/analyze.py" "$archive" --output "$scratch/recomputed"

git worktree add --detach "$scratch/solver" f8232d3
mkdir "$scratch/pass"
(
    cd "$scratch/solver"
    "$trial_python" -B -m experiments.team_integration.benchmark_trust_early plan > "$scratch/pass/plan.csv"
    cmp "$archive/plan.csv" "$scratch/pass/plan.csv"
    taskset -c "$trial_cpu" "$trial_python" -B -m experiments.team_integration.benchmark_trust_early course --output "$scratch/pass"
    "$trial_python" -B "$archive/analyze.py" "$scratch/pass"
    taskset -c "$trial_cpu" "$trial_python" -B "$archive/diagnose_b1.py" "$scratch/diagnostic"
)
```
