# Integrated solver performance on B_1, C_1, and D_1

The profiles cover the integrated solver at `a621855`, under the course's 5 s and 20 s wall-clock budgets. All runs were sequential on logical CPU 2 with one math-library thread, seed 0, and convergence recording disabled. The versions were Python 3.12.3, NumPy 2.5.5, and SciPy 1.18.1 on an i7-13650HX under WSL2.

The uninstrumented course runner measures solver wall time and sampled peak RSS. A separate pass times selected calls and counts them by stage and caller. Its call times are inclusive, so the sum of a parent and its children double-counts work. A separate `cProfile` pass identifies native calls and Python dispatch. The fixed-work measurements use saved positions and the existing kernels, with medians of five groups of 60 calls. The memory samples measure peak traced bytes for one operation separately from timing. They include NumPy buffers visible to `tracemalloc` and capture neither cumulative allocation traffic nor all native workspaces.

| Instance | Budget | Official wall time | Peak RSS | Official objective | Lifting |
|---|---:|---:|---:|---:|---|
| B_1 | 5 s | 4.163 s | 97.7 MiB | 3.721475448e-6 | Short budget |
| C_1 | 5 s | 4.241 s | 105.4 MiB | 1.279496350e-5 | Short budget |
| D_1 | 5 s | 3.521 s | 94.5 MiB | 4.312450614e-5 | Short budget |
| B_1 | 20 s | 14.736 s | 98.3 MiB | 3.636270153e-6 | Improved |
| C_1 | 20 s | 14.836 s | 105.0 MiB | 1.262562175e-5 | Improved |
| D_1 | 20 s | 7.234 s | 94.7 MiB | 4.272831871e-5 | Improved |

The targeted and `cProfile` runs also returned feasible, on-time points. Profiling can change how many steps fit, and the stages themselves have time-dependent work. For example, B_1 at 20 s took 14.736 s uninstrumented and 15.804 s in the deterministic profile. Its objective was 0.583% higher in the latter run. Use the uninstrumented pass for official time and score, the targeted pass for workload attribution, and the deterministic profiles for call structure and approximate cost of native code.

## Where the time goes

These are the second targeted pass's wall times in seconds. The first pass gave the same ordering of major costs. Initialization on C_1 and D_1 includes the auxiliary spread LM, which used 0.788–0.796 s and 0.461–0.466 s, respectively. B_1 uses hop-count MDS. The 5 s runs skip lifting as designed. The setup, seed scoring, validation, and pipeline work between stages account for the remaining time.

| Instance | Budget | Targeted total | Init | Warmup | GNC | Weighted LM polish | Initial 2D L-BFGS-B | Curvature | 3D lift | h/2 | h/8 | Final 2D L-BFGS-B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B_1 | 5 s | 4.006 | 0.102 | 0.067 | 0.975 | 1.554 | 1.304 | — | — | — | — | — |
| C_1 | 5 s | 4.244 | 0.836 | 0.097 | 1.543 | 0.887 | 0.877 | — | — | — | — | — |
| D_1 | 5 s | 3.583 | 0.500 | 0.057 | 1.033 | 1.332 | 0.657 | — | — | — | — | — |
| B_1 | 20 s | 14.869 | 0.091 | 0.073 | 0.975 | 3.004 | 1.032 | 0.032 | 6.460 | 0.691 | 0.699 | 1.805 |
| C_1 | 20 s | 14.193 | 0.852 | 0.094 | 1.560 | 2.979 | 1.105 | 0.047 | 3.448 | 1.287 | 1.300 | 1.512 |
| D_1 | 20 s | 7.418 | 0.497 | 0.057 | 1.014 | 1.796 | 0.658 | 0.031 | 1.109 | 0.783 | 0.770 | 0.694 |

### Weighted LM and GNC

The table combines warmup, GNC, and LM polish. Sparse assembly covers Jacobian CSR construction, the edge-weight diagonal, sparse products for `WJ` and `J.T @ WJ`, and conversion to the final CSR normal matrix. The CSR-to-CSC conversion inside the product is already included in assembly. CG includes preconditioner setup. These columns exclude the auxiliary spread LM, whose assembly added about 0.365 s on C_1 and 0.238 s on D_1.

| Instance | Budget | Weighted LM (s) | Sparse assembly (s) | CG (s) | CG solves | Normal-matrix matvecs in CG | Accepted trials with repeated residuals | Accepted repeat + offer geometry (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B_1 | 5 s | 2.595 | 1.035 | 0.964 | 329 | 7,258 | 190 | 0.125 |
| C_1 | 5 s | 2.525 | 0.937 | 1.022 | 233 | 5,482 | 116 | 0.117 |
| D_1 | 5 s | 2.421 | 1.072 | 0.729 | 351 | 5,064 | 205 | 0.127 |
| B_1 | 20 s | 4.050 | 1.606 | 1.517 | 515 | 10,946 | 293 | 0.195 |
| C_1 | 20 s | 4.632 | 1.926 | 1.597 | 460 | 8,034 | 241 | 0.234 |
| D_1 | 20 s | 2.867 | 1.312 | 0.794 | 444 | 5,455 | 257 | 0.160 |

- GNC called weighted LM 20 times on B_1/C_1 and 24 times on D_1. The LM calls account for more than 99.8% of GNC time. Within GNC, CG used 0.350–0.667 s and sparse assembly used 0.371–0.545 s. The GNC schedule and loss-weight callbacks are small compared with the inner solves. The residual for the final weights that the recipe discards is one extra edge pass.
- The accepted trial already has `r_new`. The accepted-step code recalculates residuals, rebuilds the Jacobian with another distance pass to get directions, and recomputes residuals for the graded score in `Budget.offer`. The last column counts the two residual-only repeats. It excludes Jacobian geometry and loss-only arithmetic, which still have to be computed. The repeated graded-score calls themselves took 0.076–0.157 s including the geometry and loss arithmetic. The pipeline separately scores each intermediate stage's returned point, at a cost of a few calls against hundreds inside LM.
- Each linearization makes a CSR weighted Jacobian, converts it to CSC in the sparse product, and converts the normal matrix back to CSR for CG. The tracked conversions across warmup, GNC, and LM took 0.25–0.54 s per run. The CSC-to-CSR normal conversion cost 0.160–0.340 s, CSR-to-CSC cost 0.077–0.162 s, and the diagonal conversion cost 0.016–0.035 s. Jacobian compressed construction alone took 0.131–0.249 s, excluding geometry and value gathering. Fixed-work tests measured 4.14–6.46 ms for the existing `J.T @ WJ` plus result conversion and 0.40–0.65 ms for `WJ.tocsc()` alone. The normal-matrix build is a larger target than any individual conversion.
- CG accounts for 0.73–1.60 s before lifting. The normal-matrix multiply path took 0.34–0.83 s, and rebuilding block-Jacobi on each solve attempt took 0.10–0.20 s. Retries reuse the same normal matrix but currently reread its diagonal blocks. On C_1 at 20 s, native CSR matvecs consumed 0.77 s across the GNC and final LM profiles. The CG loop's self time was 0.159 s, including vector updates and reductions executed from that frame. Applying the preconditioner consumed another 0.120 s. The cost is shared by native sparse work and the surrounding vector arithmetic and dispatch.

### L-BFGS-B and the curvature probe

The initial 2D optimizer ran 347–767 objective and gradient pairs per trial. Their objective and gradient methods took 0.40–0.62 ms and 0.74–1.16 ms per call, respectively. Each pair computes the same displacement, distance, and residual independently. In the 20 s planar recovery, there were 349–856 pairs plus one drop score. The recovery uses the course gather-based objective and the sparse model gradient. The objective alone took 0.74–1.17 ms per call. The duplicate geometry in 2D across both polish stages cost 0.35–0.80 s per long run, versus 0.12–0.25 s per short run. Doing the geometry once would still require computing the score, loss slope, and gradient reduction.

The fixed-work benchmark explains the cost difference between the two scoring routes. The standalone gather-and-subtract displacement took 0.41–0.63 ms versus 0.048–0.073 ms with the existing incidence multiplication. The complete course objective was about twice the cost of `Model.objective`. Any replacement should preserve the graded score or demonstrate numerical agreement and keep final official validation. The 3D route already shares displacement, distance, and residual across its objective and gradient.

| 20 s instance | 3D evaluations across lift and recovery | 3D objective + gradient (s) | Norms within it (s) | Sparse products within it (s) | Native L-BFGS-B `setulb` (s, separate profile) | Hessian / eigenproblem / verification (ms) | ARPACK matvecs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B_1 | 5,397 | 4.592 | 1.416 | 1.267 | 2.344 | 2.9 / 3.4 / 25.8 | 53 |
| C_1 | 2,641 | 3.348 | 1.023 | 0.934 | 2.002 | 3.7 / 6.8 / 36.3 | 84 |
| D_1 | 1,887 | 1.530 | 0.457 | 0.416 | 0.881 | 2.4 / 4.7 / 24.2 | 69 |

3D objective and gradient work averages 0.81–1.27 ms per evaluation, or 55–59% of the measured 3D solver stages. The native L-BFGS-B routine alone accounted for 29–33% of the separate deterministic profiles. The shape conversion that writes free coordinates into new 3D positions used 0.075–0.220 s. The `evaluate` frame's self time was 0.038–0.099 s in the deterministic pass. SciPy's memoized objective/gradient dispatch was another 0.023–0.056 s of self time. Python callback overhead is visible, but currently smaller than the edge work or the native solver. The sparse transpose is also constructed afresh for each gradient scatter even though the incidence matrix is fixed. The sparse constructor path within the 3D profiles accounted for 0.116–0.293 s, including its dispatch and validation rather than a data-format conversion on every call.

The complete curvature stage cost 31–47 ms, about 0.2–0.4% of the long runs. The eigensolve itself took 3.4–6.8 ms. It ran 53–84 sparse products inside ARPACK, consuming 1.2–3.0 ms in the sparse multiply path. The 30 official finite-difference objective calls accounted for most of the stage. A matrix-free curvature implementation has little time to recover on these inputs.

### Temporary storage

Peak traced allocation in one fixed-work call was 0.51–0.81 MiB for a 2D score, 0.57–0.87 MiB for a 2D gradient, 1.00–1.55 MiB for a 3D joint evaluation, and 2.18–3.48 MiB for a normal build. On C_1, the gather-and-subtract kernel alone peaked at 0.54 MiB against 0.27 MiB for the existing incidence multiplication. The course path materializes both endpoint gathers as well as the difference. Each duplicated 2D pass also materializes lengths and residuals. On C_1's long run, the duplicate displacement buffers alone account for at least 246 MiB of cumulative allocation across 912 paired evaluations. This lower bound counts one `m × 2` float64 array per pair and says nothing about simultaneous live memory. Packing the planar optimizer's input and gradient accounted for only 0.028–0.056 s per main polish, plus 0.025–0.063 s during final recovery. The highest-value preallocation targets are edge and sparse numeric buffers, before position copies or callback-local Python objects.

## Recommended order

The estimates use measured time shares and explicitly assumed savings at fixed work. The percentages are overlapping attribution within the runs and the projections are independent. For a budget-bound stage, a faster kernel may buy more evaluations rather than produce an earlier return. No proposed implementation was benchmarked.

| Priority | Improvement | Estimated payoff at fixed work | Complexity |
|---|---|---|---|
| 1 | Reuse sparse structure in weighted LM. Keep the Jacobian's index layout, scale its preallocated numeric rows for `WJ`, keep the CSR normal outputs, and reuse the undamped diagonal blocks across damping retries. Start with eliminating the diagonal product and predictable conversions before considering direct block assembly. | A 40–60% reduction in the measured assembly including spread would save about 0.41–0.79 s at 5 s and 0.62–1.37 s at 20 s. Estimated full-run speedup is **1.12–1.28× short** and **1.05–1.14× long**. | Medium for precomputed Jacobian indices and row scaling. Medium to high for direct fixed-pattern normal assembly, with duplicate edges, anchors, zeros and rounding to check. The estimate excludes potential preconditioner savings. |
| 2 | Share 2D edge geometry between score and gradient. Reuse accepted LM trial residuals and their directions or lengths for the Jacobian and graded score. Keep the score-before-gradient cutoff and best-feasible retention semantics. | Recovering 70–90% of the directly measured duplicated geometry would save 0.17–0.34 s short and 0.36–0.89 s long. Estimated speedup is **1.05–1.09× short** and **1.05–1.07× long**, before reducing Jacobian geometry cost. | Low to medium. The plan reuses evaluated edge terms with existing loss rules. Recovery needs equivalence checks against the official score and safeguards for a gradient that misses the cutoff. |
| 3 | Specialize the 3D edge kernel and reuse scratch arrays. Start with fixed-width length and force arithmetic using existing NumPy and SciPy, plus a cached incidence transpose. Use separate storage for retained points and SciPy-owned gradients. | If joint evaluation time falls 25–40%, it would save **0.38–1.84 s** on the long runs, or **1.05–1.14×** overall at fixed work. The short configuration has no 3D stage. | Medium for reusable NumPy buffers and transpose caching. A fused compiled edge loop and gradient scatter is higher complexity and would require an explicit dependency and cold-start decision. |

Matrix-free LM would trade each current normal-matrix multiply for Jacobian and transposed-Jacobian products plus weighting, repeated thousands of times. Its measured assembly savings would have to exceed that extra per-iteration cost and it would still need the block preconditioner. Profile the simpler sparse reuse first. Numba could help the edge loop, scatter, or CG vector updates if a future dependency decision permits it. No measured result here includes a JIT speedup, and compilation within a 5 s process could dominate the cost. Curvature and Python dispatch in GNC are lower priorities based on their measured shares.

## Reproduce

Use a fresh output directory and the project virtual environment from the repository root.

```bash
source experiments/polish/lbfgsb_polish/environment.sh
out=results/optimization-performance-repeat
run_python -m experiments.pipelines.benchmark solvers/final/lifting.py \
  --run both --only B_1.npz C_1.npz D_1.npz --output "$out/official.csv"
run_python -m experiments.speed.optimization_performance.profile_solver "$out/targeted"
run_python -m experiments.speed.optimization_performance.profile_solver "$out/cprofile" --cprofile
run_python -m experiments.speed.optimization_performance.kernel_costs "$out/targeted" "$out/kernels.csv"
run_python -m unittest discover -s tests -v
```

`targeted/runs.csv` records solver time, verified objective, and deadline status. `stages.csv`, `calls.csv`, and the lifting JSON files record stage costs, call counts, and lifting diagnostics. `cprofile/*-STAGE.prof` files can be opened with `python -m pstats`. `kernels.csv` records medians, sample ranges, retained result bytes, and peak traced bytes. The local measurements are in `results/optimization-performance-a621855/`. The repository suite passed all 85 tests.
