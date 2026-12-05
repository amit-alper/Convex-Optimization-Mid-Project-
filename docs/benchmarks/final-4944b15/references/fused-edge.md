# Fused planar objective and gradient evaluation

This experiment starts from `c7ea165`. It enables `lbfgsb(..., fused=True)` for the integrated pipeline's initial 2D polish and final zero-height recovery. The existing solver file selects the separate path. The experimental entry point selects the fused path for both callers. The 3D evaluators, sparse LM assembly, and pipeline schedule are shared by both arms.

The fused callback computes incidence displacements, lengths, and residuals once. It scores the residuals using the same loss arithmetic as the corresponding separate path, including the course Huber reduction in recovery. It then checks the score's completion time and retains eligible feasible points before computing unit directions and the analytical gradient. A late gradient can leave a valid score eligible, and a late score is discarded. Both paths use the same coordinate scaling, bounds, L-BFGS-B tolerances, and deadline reserves.

## Invocation-scoped selection

The fused entry point passes its polisher to the integrated solver for that call. The recipe and height recovery use that callable for their respective planar stages. A call that omits it uses the separate evaluator. The fixed-work and stage diagnostics also pass their instrumentation through local callables.

The overlap and nesting regressions check evaluator selection in both planar stages. Both reproduce baseline contamination on `c0abb4d`. The failure regression verifies that a fused recovery exception retains the upstream incumbent and that the next baseline call follows its original path. All 92 tests passed with the fix.

The fixed-work rerun again matched all 18 paired evaluation sequences, coordinates, and work counts exactly. Median evaluation CPU time fell 25.5–27.6% in the initial polish and 43.8–45.4% in recovery. Whole fixed-work solve CPU time fell 18.1–21.6% and 30.5–33.5%, respectively. All 12 official reruns returned valid solutions within budget. At 20 s, fused wall time fell 4.3–7.5%. Short B_1 took 11 ms longer and short C_1 took essentially the same time. The instrumented D_1 long pair matched both 2D starting and ending coordinates, with 401 initial and 349 recovery evaluations in each arm. These rerun measurements are local under `results/fused-edge-invocation-scope-c0abb4d/`.

## Numerical equivalence and fixed-work speedup

The regression tests cover squared and Huber losses, fixed anchors, repeated edges, zero-length edges, a single geometry pass per evaluation, and both cutoff cases. The fixed-work benchmark uses the same saved endpoints for both arms. The upstream start is the output of weighted LM. The recovery start drops the heights from the saved `h/8` output. The isolated evaluator ran six alternating blocks of 80 paired objective-gradient calls per case. The optimization benchmark ran three paired solves per case, also alternating order, with an 80-iteration cap and no deadline. It uses the same solver tolerances as the official runs.

All six sampled starting values and analytical gradients matched exactly. All 18 paired solves had identical objective evaluation sequences, final coordinates, and counts. The table reports medians. Each iteration and evaluation count applies to both arms.

| Instance | Stage | CPU per objective-gradient pair (µs), original → fused | Fixed-work optimizer wall time (s), original → fused | Iterations / evaluations |
|---|---|---:|---:|---:|
| B_1 | Initial polish | 1,238 → 898 | 0.153 → 0.124 | 80 / 96 |
| B_1 | Planar recovery | 1,641 → 906 | 0.165 → 0.112 | 80 / 83 |
| C_1 | Initial polish | 1,800 → 1,352 | 0.208 → 0.170 | 80 / 81 |
| C_1 | Planar recovery | 2,446 → 1,376 | 0.251 → 0.166 | 80 / 81 |
| D_1 | Initial polish | 1,192 → 862 | 0.142 → 0.123 | 80 / 91 |
| D_1 | Planar recovery | 1,540 → 858 | 0.182 → 0.123 | 80 / 82 |

Per-evaluation CPU time fell **24.9–27.7%** upstream and **43.7–44.8%** in recovery. Recovery gains more because the separate objective computes geometry with the course gather-and-subtract path. Fusion shares the geometry already needed by the sparse analytical gradient. Fixed-work optimization CPU time fell **17.7–18.9%** upstream and **32.4–33.8%** in recovery, which includes SciPy work and coordinate packing.

## Official-budget outcomes

All uninstrumented runs used the course runner with seed 0, logical CPU 2, and one math-library thread. The first pass ran the original arm first within each pair. The repeat ran the fused arm first. Both use the course's final projected objective. A negative objective change favors fusion. All 24 calls returned valid solutions inside their budgets. Lifting is disabled at 5 s and ran at 20 s on all three instances.

| Pass | Instance | Budget | Wall time (s), original → fused | Final objective, original → fused | Objective change |
|---|---|---:|---:|---:|---:|
| First | B_1 | 5 s | 3.717 → 3.549 | 3.732350977e-6 → 3.732350959e-6 | ≈0% |
| First | B_1 | 20 s | 14.538 → 13.621 | 3.631612159e-6 → 3.635087276e-6 | +0.09569% |
| First | C_1 | 5 s | 4.243 → 4.239 | 1.279521362e-5 → 1.279440646e-5 | −0.00631% |
| First | C_1 | 20 s | 15.316 → 13.668 | 1.262684195e-5 → 1.262502497e-5 | −0.01439% |
| First | D_1 | 5 s | 3.551 → 3.382 | 4.312450609e-5 → 4.312450614e-5 | ≈0% |
| First | D_1 | 20 s | 7.274 → 7.064 | 4.272831871e-5 → 4.272831871e-5 | 0% |
| Reversed | B_1 | 5 s | 3.753 → 3.736 | 3.732351003e-6 → 3.721707959e-6 | −0.28516% |
| Reversed | B_1 | 20 s | 14.266 → 13.718 | 3.635087252e-6 → 3.631612136e-6 | −0.09560% |
| Reversed | C_1 | 5 s | 4.244 → 4.242 | 1.279440686e-5 → 1.279440279e-5 | −0.00003% |
| Reversed | C_1 | 20 s | 13.852 → 13.400 | 1.262654221e-5 → 1.262654230e-5 | ≈0% |
| Reversed | D_1 | 5 s | 3.437 → 3.325 | 4.312450614e-5 → 4.312450614e-5 | 0% |
| Reversed | D_1 | 20 s | 7.399 → 6.943 | 4.272831871e-5 → 4.272831871e-5 | 0% |

At the course's 0.01% tolerance, fusion recorded three wins, eight ties and one loss. The B_1 long-budget objectives effectively exchanged places when the run order reversed. C_1's long-budget win also became a tie. Both D_1 objectives tied at both budgets. Fusion reduced total wall time in all 12 pairs, including 3.8–6.3% on long B_1, 3.3–10.8% on long C_1, and 2.9–6.2% on long D_1. Short C_1 consumed nearly the same budget in both arms.

## Stage diagnostics

A separate instrumented pass used the same six budgets and instances. Objective calculations for diagnostic rows run after the timed solver returns. The 2D rows record the actual starting point and returned point, plus the budget's retained objectives. Upstream LM iteration counts are accepted steps counted from offers. L-BFGS-B iterations count optimizer callbacks, and completed evaluations count callbacks that returned both a score and a gradient. The attempted count also includes a possible cutoff interruption. Remaining time is measured against the deadline passed to the instrumented call, including the tighter local cutoffs for planar recovery and the positive-height stages. The profiler is inside the timed solve, so its exact iteration counts can differ from the uninstrumented runs.

Each paired timing or count below is original → fused. The two objective columns score the entry and exit locations using the course loss.

| Instance | Budget | 2D stage | Wall time (s) | Iterations | Completed evaluations | Time left at start / end (s), original → fused | Entry objective, original → fused | Exit objective, original → fused |
|---|---:|---|---:|---:|---:|---|---|---|
| B_1 | 5 s | Initial | 1.141 → 1.192 | 665 → 751 | 686 → 799 | 1.573 / 0.432 → 1.533 / 0.341 | 3.74330017e-6 → 3.74563274e-6 | 3.73235095e-6 → 3.72147537e-6 |
| C_1 | 5 s | Initial | 0.802 → 0.940 | 293 → 465 | 309 → 488 | 0.809 / 0.007 → 0.945 / 0.005 | 1.28269944e-5 → 1.28107583e-5 | 1.27949984e-5 → 1.27944027e-5 |
| D_1 | 5 s | Initial | 0.629 → 0.503 | 390 → 386 | 411 → 413 | 1.371 / 0.741 → 1.389 / 0.886 | 4.32062996e-5 → 4.32061516e-5 | 4.31245061e-5 → 4.31245061e-5 |
| B_1 | 20 s | Initial | 0.970 → 0.815 | 581 → 581 | 614 → 614 | 13.133 / 12.162 → 13.192 / 12.377 | 3.73514361e-6 → 3.73514361e-6 | 3.72893301e-6 → 3.72893301e-6 |
| B_1 | 20 s | Recovery | 1.696 → 1.239 | 849 → 928 | 874 → 952 | 2.099 / 0.403 → 2.100 / 0.861 | 4.14577404e-6 → 4.19220250e-6 | 3.63472035e-6 → 3.63515240e-6 |
| C_1 | 20 s | Initial | 1.041 → 0.858 | 421 → 421 | 430 → 430 | 11.763 / 10.722 → 11.825 / 10.967 | 1.27961942e-5 → 1.27961942e-5 | 1.27956722e-5 → 1.27956722e-5 |
| C_1 | 20 s | Recovery | 1.517 → 1.251 | 507 → 572 | 518 → 585 | 4.109 / 2.592 → 4.033 / 2.783 | 1.39345512e-5 → 1.39330367e-5 | 1.26265421e-5 → 1.26265422e-5 |
| D_1 | 20 s | Initial | 0.611 → 0.495 | 379 → 379 | 401 → 401 | 13.883 / 13.272 → 13.853 / 13.358 | 4.32053018e-5 → 4.32053018e-5 | 4.31245061e-5 → 4.31245061e-5 |
| D_1 | 20 s | Recovery | 0.672 → 0.434 | 338 → 338 | 349 → 349 | 7.391 / 6.719 → 7.419 / 6.985 | 4.39992407e-5 → 4.39992407e-5 | 4.27283187e-5 → 4.27283187e-5 |

- At 20 s, the initial polish had identical input and output coordinates and identical evaluation counts on all three instances. Its wall time fell 16–19%. This isolates the 2D speedup inside the pipeline. On D_1 the recovery starts, returns, and work counts also matched exactly, and recovery time fell 35%. This pair returned the same planar solution in 6.995 s and 6.643 s.
- B_1 diverged after the matched initial polish. Both arms had the same planar incumbent, verified-lift seed objective, and 10 s lifting cap. The unchanged 3D solve used 4,675 versus 4,514 completed evaluations during about 6.46 s and entered planar recovery at different coordinates and scores. Faster recovery finished more evaluations in less time. Its starting-point difference prevents assigning the final objective difference to the fused evaluator.
- C_1 also started from the same planar incumbent at 20 s. Both arms completed 1,503 evaluations in the initial 3D solve and achieved the same objective. The time-limited shrinking-bound stages then differed and produced distinct recovery starts. At 5 s, C_1 was already different at the initial 2D entry. The measured LM polish took 38 versus 51 accepted steps, and initial 2D availability was 0.809 versus 0.945 s. Faster evaluation and the longer window raised completed evaluations from 309 to 488 while both full runs used nearly all of the internal deadline.

The matched work establishes a computational gain. Objective differences in deadline-driven runs depend on the number of steps completed and the points passed between stages. The official repeats do not establish a consistent objective advantage.

## Reproduce

Use a fresh output directory and the previously saved stage positions from [the profiling milestone](../../../../experiments/optimization_performance/README.md).

```bash
source experiments/lbfgsb_polish/environment.sh
out=results/fused-edge-evaluation-repeat
snapshots=results/optimization-performance-a621855/targeted
run_python -m unittest discover -s tests -v
run_python -m experiments.fused_edge_evaluation.fixed_work "$snapshots" "$out/fixed"
run_python -m pipelines.benchmark solvers/gnc_v5_lbfgsb_lifting.py \
  experiments/fused_edge_evaluation/fused_solver.py --only B_1.npz C_1.npz D_1.npz \
  --run both --output "$out/official.csv"
run_python -m pipelines.benchmark experiments/fused_edge_evaluation/fused_solver.py \
  solvers/gnc_v5_lbfgsb_lifting.py --only B_1.npz C_1.npz D_1.npz \
  --run both --output "$out/official-reversed.csv"
run_python -m experiments.fused_edge_evaluation.diagnostics "$out/diagnostics"
```

The [archived measurement tables](../../../../experiments/fused_edge_evaluation/measurements/) include both official run orders, fixed-work evaluation and solve timings, and stage diagnostics. The original run directory is `results/fused-edge-evaluation-c7ea165/`. Its local diagnostic NPZ files retain the coordinates entering and leaving each 2D stage and the final planar return. The local JSON files retain the full lifting reports.
