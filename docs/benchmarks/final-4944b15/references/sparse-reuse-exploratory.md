# Weighted LM sparse storage reuse

The optimized path caches the CSR Jacobian layout and CSC weighted-Jacobian layout on each model. Each LM call gets its own numeric buffers. It fills the Jacobian from the same directions, scales the CSC entries by their row weights, and reuses both transpose views. It still forms `J.T @ (WJ)` with SciPy sparse multiplication and converts the result to CSR. The two undamped block-Jacobi diagonals are computed once per linearization and used across damping retries. The diagonal shift, inverse block formula, CG tolerances, acceptance, residual evaluations, and deadline checks are shared with the original path.

The default uses the original COO-to-CSR Jacobian and `diags(w) @ J` assembly. `weighted_lm(..., reuse_sparse=True)` is opt-in. Models with custom Jacobians and models whose coordinate pattern needs duplicate summation use the original path. The benchmark entry points select their respective path for both the main recipe and the spread initializer. Sparse reuse remains experimental because the official-budget gains in wall time came with some objective regressions.

## Numerical verification and fixed work

The fixed-work benchmark starts both paths from the same archived initialization, warmup, and GNC positions. It gives each path five squared-loss warmup iterations, 25 GNC iterations at fixed `mu = 1`, and 40 Huber LM iterations. The GNC weights are recomputed as usual at accepted iterates. Three paired repetitions alternate execution order. The work is independent of deadlines, and both arms reached the iteration caps with exactly the same accepted coordinates and objective sequence.

On the public snapshots, the checks compared the Jacobian and normal matrices including their compressed structure, the weighted gradient vector, the damping diagonal, and the computed CG step. All 18 systems matched exactly, including the nine with every third edge masked to zero weight. The unit tests also cover coincident endpoints, a spread model, direct and CG steps, repeated damping attempts, reused and independent data buffers, fallback for custom Jacobians and duplicate coordinates, matched accepted scores, expiry after assembly, and the default remaining on the original path. All 90 tests passed at the checkpoint.

Totals below are medians across the three paired runs with both wall and per-thread CPU timing. Both clocks show lower cost at the same work. Conversion is part of assembly. The original path measures repeated block extraction inside CG, while the reuse path measures its one extraction per system inside assembly.

| Instance | Accepted steps | CG solves / iterations | LM wall time (s) | LM CPU time (s) | Assembly CPU time (s) | Conversion CPU time (s) | CG CPU time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| B_1 | 70 | 104 / 2,587 | 0.954 → 0.755 | 1.003 → 0.795 | 0.509 → 0.334 | 0.119 → 0.072 | 0.369 → 0.339 |
| C_1 | 70 | 133 / 2,435 | 1.341 → 1.078 | 1.490 → 1.197 | 0.756 → 0.519 | 0.177 → 0.120 | 0.535 → 0.481 |
| D_1 | 70 | 108 / 1,889 | 0.816 → 0.619 | 0.907 → 0.688 | 0.487 → 0.319 | 0.109 → 0.067 | 0.293 → 0.252 |

Fixed-work LM CPU time fell 19.6–24.2%, assembly fell 31.3–34.4%, and conversion fell 32.1–39.3%. The timed CG path fell 8.3–14.0%, in part because repeated block extraction moved out of it. The first wall-clock pass also reduced total LM time on all three instances by 19.4–21.2%. An intermediate wall-clock pass was noisy. For example, it measured D_1 LM at 0.839 s → 1.206 s despite identical work and a 93% rise in measured CG time. That pass remains in `fixed-wall-repeat/`. The third pass added the per-thread clock and again showed lower LM time in every paired repetition.

## Official budgets

These ground-truth wall times and sampled peak RSS are from the course runner with seed 0, one math-library thread, and logical CPU 2. Each original/reuse pair ran sequentially. Final objectives below use the course's scoring. Lifting is gated off at 5 s and ran at 20 s for all three instances.

| Instance | Budget | Objective, original → reuse | Wall time (s), original → reuse | Peak RSS (MiB), original → reuse |
|---|---:|---:|---:|---:|
| B_1 | 5 s | 3.732350962e-6 → 3.732350945e-6 | 3.916 → 3.698 | 99.7 → 95.3 |
| B_1 | 20 s | 3.632078347e-6 → 3.634668405e-6 | 14.351 → 14.124 | 99.3 → 98.3 |
| C_1 | 5 s | 1.279520978e-5 → 1.279567226e-5 | 4.243 → 4.243 | 109.5 → 107.6 |
| C_1 | 20 s | 1.262654232e-5 → 1.262654249e-5 | 13.676 → 12.904 | 107.1 → 107.7 |
| D_1 | 5 s | 4.312450608e-5 → 4.312450608e-5 | 3.513 → 3.014 | 96.2 → 95.7 |
| D_1 | 20 s | 4.272831871e-5 → 4.272831871e-5 | 6.896 → 6.328 | 97.6 → 97.8 |

All 12 calls finished inside the official budgets. Wall time fell by 1.6–14.2% in five pairs. C_1 used the same available time at 5 s. Peak RSS moved between −4.4 and +0.5 MiB. At the course's 0.01% objective tolerance, five objectives tied. The B_1 20 s objective was 0.071% higher with reuse in this pass. Fixed-work runs isolate the numerical path from the time-dependent stages of the integrated solver.

The second pass reversed arm order and simplified the control wrapper to reduce its own resident memory. All 12 calls again returned on time. The long-budget pipeline saved 0.50 s on B_1, 1.32 s on C_1, and 0.87 s on D_1. D_1 maintained the same outcomes at both budgets and reduced its runtime in both passes. B_1's 20 s objective was higher with reuse in both passes. The repeat also regressed on B_1 at 5 s and narrowly crossed the objective tolerance on C_1 at 20 s. Across both passes the result was eight ties and four regressions. RSS differences varied by arm and case and show no consistent reduction.

| Instance | Budget | Objective, original → reuse | Objective change | Wall time (s), original → reuse | Peak RSS (MiB), original → reuse |
|---|---:|---:|---:|---:|---:|
| B_1 | 5 s | 3.731141284e-6 → 3.747549030e-6 | +0.43975% | 4.239 → 4.236 | 99.1 → 97.1 |
| B_1 | 20 s | 3.632333359e-6 → 3.641895632e-6 | +0.26325% | 14.384 → 13.884 | 97.6 → 97.7 |
| C_1 | 5 s | 1.279440994e-5 → 1.279567218e-5 | +0.00987% | 4.244 → 4.243 | 104.8 → 109.1 |
| C_1 | 20 s | 1.262502481e-5 → 1.262654236e-5 | +0.01202% | 13.767 → 12.444 | 105.1 → 108.8 |
| D_1 | 5 s | 4.312450611e-5 → 4.312450608e-5 | ≈0% | 3.489 → 2.974 | 93.5 → 95.8 |
| D_1 | 20 s | 4.272831871e-5 → 4.272831871e-5 | 0% | 7.098 → 6.224 | 95.0 → 95.8 |

## Profiled official budgets

These measurements come from a separate instrumented pass at the same budgets. Each row totals warmup, GNC, LM polish, and spread where applicable. Assembly includes Jacobian and normal formation, workspace setup, and the optimized diagonal-block extraction. Conversion is part of assembly. The original path extracts the blocks inside CG, so that cost is part of its CG time. CG iterations are counted with an instrumented callback. Changes in work done under deadlines can affect these totals.

| Instance | Budget | Weighted LM time (s) | Assembly (s) | Conversion (s) | CG (s) | Accepted LM steps | CG solves | CG iterations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B_1 | 5 s | 2.608 → 2.521 | 1.298 → 1.042 | 0.291 → 0.221 | 0.980 → 1.069 | 189 → 222 | 328 → 387 | 6,930 → 7,968 |
| B_1 | 20 s | 4.169 → 3.237 | 2.066 → 1.336 | 0.463 → 0.283 | 1.565 → 1.383 | 293 → 293 | 515 → 515 | 10,453 → 10,453 |
| C_1 | 5 s | 3.238 → 3.036 | 1.588 → 1.287 | 0.353 → 0.258 | 1.248 → 1.292 | 154 → 181 | 304 → 351 | 6,478 → 7,576 |
| C_1 | 20 s | 5.055 → 4.490 | 2.661 → 2.032 | 0.602 → 0.416 | 1.724 → 1.697 | 271 → 271 | 515 → 515 | 8,606 → 8,606 |
| D_1 | 5 s | 2.872 → 2.574 | 1.634 → 1.300 | 0.361 → 0.265 | 0.822 → 0.783 | 240 → 287 | 418 → 502 | 5,284 → 5,553 |
| D_1 | 20 s | 3.201 → 2.344 | 1.855 → 1.202 | 0.410 → 0.243 | 0.879 → 0.699 | 287 → 287 | 502 → 502 | 5,553 → 5,553 |

The short-budget runs accepted 15–20% more LM steps in this pass. Each 20 s pair matched its LM and CG counts. Sparse reuse reduced the CSR-to-CSC conversion count from one per linearization to one per model, or two for C_1 and D_1 including spread. The CSC-to-CSR normal output conversion still happens once per linearization. The instrumented C_1 20 s run illustrates the difference between stage and pipeline speedup. Reuse cut weighted LM time by 0.565 s, but lifting and recovery took 0.965 s longer and the full run took 0.640 s longer. All 12 instrumented runs also finished on time.

## Reproduce

Use a new output directory, the project virtual environment, and the archived profiling snapshots from [the profiling milestone](../../../../experiments/optimization_performance/README.md).

```bash
source experiments/lbfgsb_polish/environment.sh
out=results/weighted-lm-sparse-reuse-repeat
snapshots=results/optimization-performance-a621855/targeted
run_python -m unittest discover -s tests -v
run_python -m experiments.weighted_lm_sparse_reuse.benchmark "$out/fixed" --snapshots "$snapshots"
run_python -m pipelines.benchmark experiments/weighted_lm_sparse_reuse/control_solver.py \
  experiments/weighted_lm_sparse_reuse/reuse_solver.py --run both --only B_1.npz C_1.npz D_1.npz --output "$out/official.csv"
run_python -m pipelines.benchmark experiments/weighted_lm_sparse_reuse/reuse_solver.py \
  experiments/weighted_lm_sparse_reuse/control_solver.py --run both --only B_1.npz C_1.npz D_1.npz --output "$out/official-reversed.csv"
run_python -m experiments.weighted_lm_sparse_reuse.benchmark "$out/profile" --profile
```

The generated data is held locally under `results/weighted-lm-sparse-reuse-c7ea165/`. `official.csv` and `official-reversed.csv` give the uninstrumented time and RSS. In those archived runs `solvers/gnc_v5_lbfgsb_lifting.py` selected sparse reuse before the opt-in entry point was added. `fixed/verification.csv` records the system and step comparisons. `fixed/fixed-work.csv` and `profile/profiled-lm.csv` give LM timing and operation counts by stage. `profile/profiled-runs.csv` gives the scores and wall times from the instrumented official-budget pairs.
