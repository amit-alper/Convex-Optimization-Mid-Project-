# Integrating height continuation

`solvers/final/lifting.py` is a separate solver entry point. It runs the existing `gnc_v5 + L-BFGS-B` recipe with its original deadline and runs the reviewed dimension-lifting and gradual height recovery from the best planar point it produced. The stage is eligible for a Huber loss with a budget of at least 20 s and starts only if at least 2 s remain on the recipe's internal clock. Its cap is the earlier of ten seconds after entry and the existing 85%-of-budget deadline. The lift and continuation use the previously reviewed parameters. The returned incumbent changes only after an on-time official score and feasibility check show a better planar point.

The original entry points can be benchmarked independently. The integrated entry point also exposes `solve(param, max_time, lifting=False)` for callers that want to turn the last stage off. Its diagnostic trace uses planar snapshots throughout and records the incumbent at the start of lifting. The curvature probe and positive-height recovery do not emit planar iterates.

## Measurement

All benchmarks use the course runner with seed 0, one logical CPU and one math-library thread. The full matrix covers all 12 public instances at 5 s and 20 s for each solver. The primary measurements ran the two baselines in one batch, followed by the integrated variant. Targeted repeats compare all three solvers within each case. Pairwise ties use the course's 0.01% relative tolerance. Reported memory is the solver child's peak resident memory sampled by the course runner.

Stage timings and the three convergence viewers come from a separate diagnostic pass on long-budget Huber instances. Upstream stage durations are differences between terminal offer timestamps. The lifting stage durations come from explicit timers. The viewer overlays use the original primary-run baseline scores. The traced and official runs can differ in iteration counts.

## Results

All 72 primary trials returned valid solutions within the official budgets. The integrated variant won on every 20 s Huber case and tied on the three 20 s squared-loss cases. Its Huber improvements over the L-BFGS-B baseline ranged from 0.452% to 2.926%, with a median of 0.919%.

| Pairwise comparison | 5 s wins / ties / losses | 20 s wins / ties / losses | Total wins / ties / losses |
|---|---:|---:|---:|
| L-BFGS-B vs original | 4 / 8 / 0 | 1 / 11 / 0 | 5 / 19 / 0 |
| Lifting vs original | 4 / 8 / 0 | 9 / 3 / 0 | 13 / 11 / 0 |
| Lifting vs L-BFGS-B | 0 / 11 / 1 | 9 / 3 / 0 | 9 / 14 / 1 |

### 5 s primary objectives

| Instance | Original objective | L-BFGS-B objective | Integrated entry objective | Reduction vs L-BFGS-B |
|---|---:|---:|---:|---:|
| A_1 | 9.715802159e−7 | 9.715802159e−7 | 9.715802159e−7 | ≈0% |
| A_2 | 1.254128671e−6 | 1.254128671e−6 | 1.254128671e−6 | ≈0% |
| A_3 | 1.254909840e−6 | 1.254909840e−6 | 1.254909840e−6 | ≈0% |
| B_1 | 3.735105062e−6 | 3.721707959e−6 | 3.732351003e−6 | −0.28597% |
| B_2 | 3.987775566e−6 | 3.987779919e−6 | 3.987779921e−6 | ≈0% |
| B_3 | 3.332161638e−6 | 3.331813776e−6 | 3.331813809e−6 | ≈0% |
| C_1 | 1.279558558e−5 | 1.279448753e−5 | 1.279470786e−5 | −0.00172% |
| C_2 | 1.432809976e−5 | 1.432751009e−5 | 1.432751011e−5 | ≈0% |
| C_3 | 1.413724645e−5 | 1.412032700e−5 | 1.412045116e−5 | −0.00088% |
| D_1 | 4.312502999e−5 | 4.312450608e−5 | 4.312450609e−5 | ≈0% |
| D_2 | 3.693969709e−5 | 3.693942163e−5 | 3.693942160e−5 | ≈0% |
| D_3 | 3.279947796e−5 | 3.277317280e−5 | 3.277317281e−5 | ≈0% |

### 20 s primary objectives

| Instance | Original objective | L-BFGS-B objective | Integrated entry objective | Reduction vs L-BFGS-B |
|---|---:|---:|---:|---:|
| A_1 | 9.715802159e−7 | 9.715802159e−7 | 9.715802159e−7 | ≈0% |
| A_2 | 1.254128671e−6 | 1.254128671e−6 | 1.254128671e−6 | ≈0% |
| A_3 | 1.254909840e−6 | 1.254909840e−6 | 1.254909840e−6 | ≈0% |
| B_1 | 3.734456598e−6 | 3.728933010e−6 | 3.636516049e−6 | 2.47838% |
| B_2 | 3.986533544e−6 | 3.986533641e−6 | 3.873107854e−6 | 2.84522% |
| B_3 | 3.331813696e−6 | 3.331813780e−6 | 3.234325600e−6 | 2.92598% |
| C_1 | 1.279567462e−5 | 1.279567216e−5 | 1.262654222e−5 | 1.32177% |
| C_2 | 1.432751004e−5 | 1.432751009e−5 | 1.426270997e−5 | 0.45228% |
| C_3 | 1.412013877e−5 | 1.412009334e−5 | 1.400256584e−5 | 0.83234% |
| D_1 | 4.312470649e−5 | 4.312450608e−5 | 4.272831871e−5 | 0.91871% |
| D_2 | 3.693942152e−5 | 3.693942157e−5 | 3.671571903e−5 | 0.60559% |
| D_3 | 3.278567640e−5 | 3.278493484e−5 | 3.258729776e−5 | 0.60283% |

| Primary cohort | Solver | Median runtime [min, max] | Median peak memory [min, max] |
|---|---|---:|---:|
| All 5 s | Original | 4.252 s [0.046, 4.256] | 77.9 MiB [57.9, 90.9] |
| All 5 s | L-BFGS-B | 3.567 s [0.016, 4.240] | 94.0 MiB [74.8, 107.6] |
| All 5 s | Lifting | 3.594 s [0.014, 4.245] | 95.7 MiB [74.4, 106.4] |
| 20 s Huber | Original | 17.003 s [9.483, 17.029] | 80.8 MiB [76.5, 90.8] |
| 20 s Huber | L-BFGS-B | 5.528 s [3.742, 10.322] | 96.4 MiB [91.2, 105.5] |
| 20 s Huber | Lifting | 12.655 s [7.251, 15.319] | 97.8 MiB [90.2, 107.4] |

The integrated stage was disabled for all 12 short-budget cases and the three long-budget squared-loss cases A_1, A_2, and A_3.

## Stage diagnostics

All nine eligible diagnostic trials ran the lifting stage and improved their same-run planar incumbent. Remaining time at entry ranged from 7.049 to 13.306 s. The measured lifting stage, including setup and validation, used 3.155–9.731 s. C_3 and D_3 were capped by the existing overall deadline. The other cases received the 10 s cap.

All times below are in seconds.

| Instance | Upstream | Cap | Curvature | 3D solve | h/2 | h/8 | Planar recovery | Total lifting stage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B_1 | 4.771 | 10.000 | 0.031 | 6.463 | 0.692 | 0.697 | 1.845 | 9.731 |
| B_2 | 5.920 | 10.000 | 0.032 | 3.170 | 1.351 | 0.815 | 1.280 | 6.650 |
| B_3 | 4.797 | 10.000 | 0.026 | 2.364 | 1.215 | 1.211 | 1.282 | 6.101 |
| C_1 | 6.344 | 10.000 | 0.050 | 3.307 | 1.318 | 1.325 | 1.648 | 7.652 |
| C_2 | 5.353 | 10.000 | 0.045 | 2.720 | 1.408 | 1.182 | 0.986 | 6.345 |
| C_3 | 8.039 | 8.961 | 0.050 | 3.234 | 1.127 | 1.131 | 1.592 | 7.137 |
| D_1 | 3.819 | 10.000 | 0.029 | 1.073 | 0.722 | 0.695 | 0.635 | 3.155 |
| D_2 | 3.694 | 10.000 | 0.027 | 1.094 | 0.652 | 0.700 | 0.913 | 3.388 |
| D_3 | 9.951 | 7.049 | 0.027 | 1.871 | 0.931 | 0.855 | 1.030 | 4.716 |

Median upstream stage times were 0.444 s for initialization, 0.059 s for squared warmup, 0.965 s for GNC, 2.720 s for weighted LM, and 0.823 s for L-BFGS-B. Final lifting validation used 0.7–1.6 ms per diagnostic trial. `stages.csv` contains each upstream stage by instance.

## Timing variability

The repeat set includes a discrepancy between the two short-budget L-BFGS-B runs, short-budget results near the course tie threshold, and long-budget cases where the diagnostic objective differed from the primary objective by more than 0.05%. These rules selected B_1, B_3, and C_1 at 5 s and B_1 and D_3 at 20 s. The primary counts above retain every original trial.

At 5 s, the integrated entry point scored 0.286% above L-BFGS-B on the first B_1 run and 0.00623% above on the repeat, which is a tie. Both entries used the same recipe there. The two narrow B_3 wins over original `gnc_v5` became ties on repeat. C_1 remained a tie among all three entries.

| 20 s repeat | Primary lifting gain vs L-BFGS-B | Repeat lifting gain vs L-BFGS-B | Repeat lifting gain vs original |
|---|---:|---:|---:|
| B_1 | 2.47838% | 2.43404% | 2.57835% |
| D_3 | 0.60283% | 0.73726% | 0.73726% |

All 15 repeat trials finished within budget. All 85 tests passed, including the integration checks for gating, deadline caps, incumbent retention, and trace compatibility.

## Reproduce

From the repository root with the project virtual environment and requirements installed:

```bash
source experiments/polish/lbfgsb_polish/environment.sh
out=results/lifting-integration-repeat
run_python -m experiments.pipelines.benchmark solvers/final/gnc_pipeline.py solvers/final/lbfgsb_polish.py \
  --run both --output "$out/baselines.csv"
run_python -m experiments.pipelines.benchmark solvers/final/lifting.py \
  --run both --output "$out/integrated.csv"
run_python -m experiments.lifting.lifting_integration.diagnostics "$out" --baselines "$out/baselines.csv"
run_python -m experiments.pipelines.benchmark solvers/final/gnc_pipeline.py solvers/final/lbfgsb_polish.py solvers/final/lifting.py \
  --run short --only B_1.npz B_3.npz C_1.npz --output "$out/repeat-short.csv"
run_python -m experiments.pipelines.benchmark solvers/final/gnc_pipeline.py solvers/final/lbfgsb_polish.py solvers/final/lifting.py \
  --run long --only B_1.npz D_3.npz --output "$out/repeat-long.csv"
run_python -m unittest discover -s tests -v
```

The shared `experiments.pipelines.record_trace` CLI also accepts the integrated solver with `--run long`.

The measured artifacts are stored locally in the ignored `results/lifting-integration-4e2ebe2/` directory. `official.csv` combines the 72 primary trial rows with objective, runtime, peak memory, and deadline status. `repeat-short.csv` and `repeat-long.csv` preserve the 15 repeat trials. `stages.csv` and the B_1, C_1, and D_1 HTML and NPZ files preserve the diagnostic measurements and convergence traces.
