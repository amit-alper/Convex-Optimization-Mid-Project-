# Height-bound continuation

This standalone experiment compares recovery from the same optimized 3D point. Abrupt recovery drops all heights and runs the reviewed planar L-BFGS-B. Gradual recovery first uses bounds of ±`h/2` and ±`h/8`, where `h` is the peak absolute height of the starting 3D point. Before each stage it scales the heights together to meet the new bound. The zero-height solve uses the same reviewed planar optimizer as abrupt recovery, with height variables eliminated. The course distance loss, analytical gradients, planar box, and fixed anchors are shared by both methods.

The positive-height stages end by 20% and 40% of the recovery window, leaving at least 60% for the zero-height solve. Unused time carries forward. Each trial keeps the best official feasible planar score among the original incumbent, the zero-height seed, and the points scored during planar polishing. All work ran sequentially on logical CPU 2 with one math-library thread.

An objective must finish strictly before its stage cutoff to be used. Both sides of a curvature probe must finish in time, and a rescaled seed scored late leaves the previous configuration in place. Final feasibility and course-objective validation count toward the measured trial runtime.

## Budget scope

The graph-patch, dimension-lifting, and height-continuation experiments all used additional budgets from precomputed planar incumbents. Constructing the incumbent was outside each timed trial. The 2 s and 5 s comparisons also reused precomputed 3D points, so those budgets cover recovery alone. The 10 s comparisons charged curvature analysis, a fresh lift, and recovery from the saved planar incumbent. The official solver's total runtime would also include producing that incumbent.

## Recovery from saved 3D points

The 2 s and 5 s trials reused the archived 3D configuration for each instance. Model setup, rescaling, scoring, and optimization count toward the recovery limit.

| Instance | Original planar incumbent | Saved 3D objective | Starting peak height | Objective on abrupt drop |
|---|---:|---:|---:|---:|
| B_1 | 3.728933010e−6 | 3.235951611e−6 | 0.052535 | 5.160536903e−6 |
| C_1 | 1.279567216e−5 | 1.126022057e−5 | 0.073158 | 1.580030575e−5 |
| D_1 | 4.312450608e−5 | 3.808594179e−5 | 0.080414 | 5.129808099e−5 |

| Instance | Recovery budget | Abrupt retained objective | Gradual retained objective | Gain vs incumbent, abrupt / gradual | Runtime, abrupt / gradual |
|---|---:|---:|---:|---:|---:|
| B_1 | 2 s | 3.728933010e−6 | 3.651640215e−6 | 0% / 2.07279% | 1.513 / 1.980 s |
| B_1 | 5 s | 3.728933010e−6 | 3.650455242e−6 | 0% / 2.10456% | 1.501 / 3.323 s |
| C_1 | 2 s | 1.270410581e−5 | 1.261919330e−5 | 0.71560% / 1.37921% | 1.979 / 1.978 s |
| C_1 | 5 s | 1.270409020e−5 | 1.262560840e−5 | 0.71573% / 1.32907% | 2.736 / 3.912 s |
| D_1 | 2 s | 4.297220318e−5 | 4.273180710e−5 | 0.35317% / 0.91062% | 1.675 / 1.461 s |
| D_1 | 5 s | 4.297220318e−5 | 4.272831871e−5 | 0.35317% / 0.91871% | 1.676 / 2.178 s |

Gradual recovery won all six matched comparisons. The 2 s schedule yielded the better gradual solution on C_1, by 0.0501 percentage points of improvement over the incumbent. Abrupt recovery on B_1 retained the original incumbent at both budgets.

The entries below give each gradual stage's end objective, remaining peak height, and runtime. The zero-stage objective is planar. The final retained score may also come from the original incumbent.

| Instance | Budget | h/2 objective / height / time | h/8 objective / height / time | Zero objective / height / time |
|---|---:|---:|---:|---:|
| B_1 | 2 s | 3.236527e−6 / 0.026267 / 0.390 s | 3.303203e−6 / 0.006567 / 0.397 s | 3.651640e−6 / 0 / 1.189 s |
| B_1 | 5 s | 3.235268e−6 / 0.026267 / 0.991 s | 3.296718e−6 / 0.006567 / 0.900 s | 3.650455e−6 / 0 / 1.429 s |
| C_1 | 2 s | 1.126108e−5 / 0.036579 / 0.391 s | 1.163488e−5 / 0.009145 / 0.396 s | 1.261919e−5 / 0 / 1.185 s |
| C_1 | 5 s | 1.126098e−5 / 0.036579 / 0.991 s | 1.164159e−5 / 0.009145 / 0.998 s | 1.262561e−5 / 0 / 1.918 s |
| D_1 | 2 s | 3.811857e−5 / 0.040207 / 0.391 s | 4.064082e−5 / 0.010052 / 0.397 s | 4.273181e−5 / 0 / 0.670 s |
| D_1 | 5 s | 3.811836e−5 / 0.040207 / 0.764 s | 4.065439e−5 / 0.010052 / 0.747 s | 4.272832e−5 / 0 / 0.665 s |

## Complete 10-second lift and recovery

The recovery-only gains exceeded the course's 0.01% comparison tolerance. The complete comparison regenerated a single common lift per instance using the preceding experiment's curvature analysis and 65% lifting allocation. Both recovery methods were charged the actual time for that shared computation, including model setup, curvature, and optimization in 3D. Each started recovery with the same remaining balance and the same lifted coordinates.

| Instance | Shared 3D objective | Shared peak height | Curvature / 3D lift / total preparation |
|---|---:|---:|---:|
| B_1 | 3.235948657e−6 | 0.052300 | 0.031 / 6.462 / 6.495 s |
| C_1 | 1.126022057e−5 | 0.073158 | 0.047 / 3.170 / 3.220 s |
| D_1 | 3.808594179e−5 | 0.080414 | 0.032 / 1.115 / 1.149 s |

| Instance | Abrupt retained objective | Gradual retained objective | Gain vs incumbent, abrupt / gradual | Total time, abrupt / gradual |
|---|---:|---:|---:|---:|
| B_1 | 3.728933010e−6 | 3.635087267e−6 | 0% / 2.51669% | 8.203 / 9.286 s |
| C_1 | 1.270409020e−5 | 1.262654223e−5 | 0.71573% / 1.32177% | 5.879 / 7.518 s |
| D_1 | 4.297220318e−5 | 4.272831871e−5 | 0.35317% / 0.91871% | 2.849 / 3.362 s |

Gradual recovery lowered the retained planar objective on all three instances under the 10 s additional budget.

| Instance | h/2 objective / height / time | h/8 objective / height / time | Zero objective / height / time |
|---|---:|---:|---:|
| B_1 | 3.235721e−6 / 0.026150 / 0.691 s | 3.296279e−6 / 0.006538 / 0.698 s | 3.635087e−6 / 0 / 1.399 s |
| C_1 | 1.126097e−5 / 0.036579 / 1.346 s | 1.163937e−5 / 0.009145 / 1.352 s | 1.262654e−5 / 0 / 1.596 s |
| D_1 | 3.811836e−5 / 0.040207 / 0.767 s | 4.065439e−5 / 0.010052 / 0.762 s | 4.272832e−5 / 0 / 0.682 s |

On the complete runs, gradual recovery entered the zero-height solve at `4.174563066e-6`, `1.393286288e-5`, and `4.399924069e-5`, respectively. The corresponding abrupt seeds scored `5.153182071e-6`, `1.580030575e-5`, and `5.129808099e-5`. All six seeds were above their planar incumbents. The improvements appeared during planar polishing.

All 18 continuation trials returned within budget. The six standalone dimension-lifting reruns also finished on time and reproduced retained gains of 0%, 0.71573%, and 0.35317%. The comparisons used one trial per method, instance, and budget. All 80 tests passed, including the deadline and final-validation regressions.

## Reproduce

Run from the repository root with the project virtual environment and the saved incumbent and lift artifacts under `results/`.

```bash
source experiments/polish/lbfgsb_polish/environment.sh
starts=results/patch-escape-e0e83fe/incumbents
output=results/lifting-continuation-repeat
run_python -m unittest discover -s tests -p test_lifting_continuation.py -v
run_python -m experiments.lifting.lifting_continuation.benchmark "$starts" "$output/isolated" \
  --saved-lifts results/dimension-lifting-e0e83fe
run_python -m experiments.lifting.lifting_continuation.benchmark "$starts" "$output/complete" --complete
run_python -m experiments.lifting.dimension_lifting.benchmark "$starts" "$output/dimension-lifting" \
  --perturbations results/patch-escape-e0e83fe/trials.csv
```

The local `trials.csv` files record retained and polished objectives. The `stages.csv` files also record each entry score after rescaling and each stage's ending height, score, and time. The complete run writes `preparation.csv` and the shared 3D points. The remaining NPZ files save the retained planar solutions.
