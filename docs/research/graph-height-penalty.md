# Graph-height penalty continuation

Archived from `feature/graph-height-penalty` at `7899e20`. The reproduction commands refer to that experiment checkout and its saved inputs.

This standalone comparison starts both methods from the same saved 3D solution above the same converged planar incumbent. The shrinking-bound arm rescales the heights and solves under bounds of `±h/2` and `±h/8`. The penalty arm keeps the original height box of `±0.25` and adds `λ E(z)/2` to the course 3D loss, where `E(z) = mean_edges((z_i - z_j)^2)`. It solves two fresh L-BFGS-B problems at `λ = γ/4` and `λ = 4γ`. Both arms then drop heights and run the reviewed planar L-BFGS-B. Anchors, planar bounds, solver tolerances, and incumbent retention are shared.

The archived direction `v` is the first verified mode that seeded each lift. Its anchor entries are zero. At the original planar incumbent, `γ = -sum_edges(c_e (v_i - v_j)^2) / sum_edges((v_i - v_j)^2)`. Therefore the directional height curvature at that point is `(λ - γ) E(v)`. This identity describes curvature along `v` at the original incumbent. A missing, non-finite, or otherwise invalid scale bypasses the two positive-height stages. The planar solve can still improve the original incumbent.

Each pass ran one trial per arm, instance, and budget, sequentially on logical CPU 2 with one math-library thread. The 2 s and 5 s budgets start after the saved planar and lifted configurations are loaded. Model setup, gamma, scoring, optimizer work, and final course feasibility and objective checks count toward the limit. The positive-height cutoffs are 20% and 40% of the window after the 15 ms finalization reserve. Each planar optimizer receives the same fixed 60% share, after scoring the zero-height seed and subject to the overall work cutoff. Only points scored before their stage cutoff are eligible. The original planar incumbent remains eligible throughout.

## Recovery from identical saved lifts

The penalty won three of six comparisons in both passes at the course's 0.01% comparison tolerance. It lost both B_1 comparisons and the 2 s C_1 comparison. It won on C_1 at 5 s and on D_1 at both budgets. Both arms received exactly 1.191 s of planar polishing time at 2 s and 2.991 s at 5 s. The tables report the second pass. Relative change is computed against the shrinking-bound objective, with negative values favoring the penalty.

| Instance | Planar incumbent | Saved 3D objective | Initial energy | Initial peak height | γ |
|---|---:|---:|---:|---:|---:|
| B_1 | 3.728933010e-6 | 3.235951611e-6 | 6.2414e-5 | 0.052535 | 0.183386888 |
| C_1 | 1.279567216e-5 | 1.126022057e-5 | 1.7674e-4 | 0.073158 | 0.135403410 |
| D_1 | 4.312450608e-5 | 3.808594179e-5 | 6.0013e-4 | 0.080414 | 0.130838020 |

| Instance | Budget (s) | Bounds final | Penalty final | Penalty change | Gain vs incumbent, bounds / penalty | Runtime (s), bounds / penalty |
|---|---:|---:|---:|---:|---:|---:|
| B_1 | 2 | 3.652155740e-6 | 3.719009606e-6 | +1.8305% | 2.0590% / 0.2661% | 1.975 / 1.974 |
| B_1 | 5 | 3.635320895e-6 | 3.717624446e-6 | +2.2640% | 2.5104% / 0.3033% | 3.525 / 2.001 |
| C_1 | 2 | 1.261836728e-5 | 1.262900653e-5 | +0.0843% | 1.3857% / 1.3025% | 1.973 / 1.977 |
| C_1 | 5 | 1.262067352e-5 | 1.258180639e-5 | −0.3080% | 1.3676% / 1.6714% | 4.100 / 2.007 |
| D_1 | 2 | 4.273180708e-5 | 4.271147701e-5 | −0.0476% | 0.9106% / 0.9578% | 1.498 / 0.802 |
| D_1 | 5 | 4.272831871e-5 | 4.271126788e-5 | −0.0399% | 0.9187% / 0.9582% | 2.277 / 1.441 |

Each triple below follows the first positive-height solve, the second positive-height solve, and the zero-height solve. The objective changes compare each stage's post-rescaling or reweighted seed against its own final objective. The bound stages minimize the original loss and the penalty stages minimize their respective `Q_λ`.

| Instance | Budget (s) | Arm | Height energy after first → second solve | Stage times (s) | Evaluations | Stage objective changes |
|---|---:|---|---:|---:|---:|---:|
| B_1 | 2 | Bounds | 5.71e-5 → 3.58e-5 | 0.388 / 0.397 / 1.186 | 240 / 283 / 617 | −25.649% / −29.151% / −13.411% |
| B_1 | 2 | Penalty | 3.78e-6 → 4.27e-12 | 0.388 / 0.397 / 1.185 | 245 / 253 / 599 | −20.686% / −25.648% / −0.010% |
| B_1 | 5 | Bounds | 5.59e-5 → 3.56e-5 | 0.986 / 1.000 / 1.536 | 658 / 658 / 719 | −25.680% / −28.366% / −13.339% |
| B_1 | 5 | Penalty | 3.76e-6 → 2.52e-14 | 0.983 / 1.002 / 0.012 | 620 / 648 / 3 | −20.721% / −25.536% / <0.001% decrease |
| C_1 | 2 | Bounds | 1.76e-4 → 9.10e-5 | 0.387 / 0.397 / 1.184 | 179 / 182 / 407 | −18.781% / −23.510% / −9.235% |
| C_1 | 2 | Penalty | 2.62e-5 → 3.16e-11 | 0.386 / 0.398 / 1.186 | 149 / 166 / 409 | −12.305% / −34.033% / −0.007% |
| C_1 | 5 | Bounds | 1.77e-4 → 9.07e-5 | 0.982 / 1.002 / 2.110 | 426 / 434 / 721 | −18.781% / −23.662% / −9.207% |
| C_1 | 5 | Penalty | 2.31e-5 → 5.18e-14 | 0.985 / 0.998 / 0.018 | 423 / 420 / 3 | −12.702% / −31.305% / <0.001% decrease |
| D_1 | 2 | Bounds | 5.69e-4 → 1.49e-4 | 0.389 / 0.397 / 0.709 | 284 / 290 / 353 | −16.006% / −16.869% / −2.925% |
| D_1 | 2 | Penalty | 8.00e-5 → 1.59e-13 | 0.389 / 0.397 / 0.012 | 235 / 242 / 3 | −11.907% / −30.912% / <0.001% decrease |
| D_1 | 5 | Bounds | 5.69e-4 → 1.48e-4 | 0.830 / 0.789 / 0.654 | 553 / 551 / 350 | −16.006% / −16.816% / −2.889% |
| D_1 | 5 | Penalty | 8.03e-5 → 3.25e-16 | 0.826 / 0.602 / 0.010 | 537 / 393 / 2 | −11.911% / −31.001% / 0% |

The stronger penalty left energy between `3.25e-16` and `3.16e-11`, with peak height between `2.58e-7` and `1.73e-4`. All three 5 s penalty trials needed only two or three planar objective evaluations, including the drop score. At 5 s on C_1, the unpenalized 3D loss rose from `1.126022057e-5` at the shared lift to `1.204983301e-5` after the first solve and `1.258180639e-5` after the second, as the height energy fell. The penalized objectives decreased from `1.425162179e-5` to `1.244143136e-5` and from `1.831540670e-5` to `1.258180641e-5` within the two stages. Dropping heights and polishing gave `1.258180639e-5`. The earlier drop to near-zero height also occurred on B_1, where shrinking bounds led to the better planar solution.

## Complete 10-second lift and recovery

The recovery-only wins warranted a fresh matched lift per instance. Both arms were charged the full measured setup, curvature analysis, and reviewed 3D solve before receiving the same remaining allowance. Computing the original planar incumbent was outside the budget. B_1 reached the reviewed 3D stage cutoff in both passes. The following are the second-pass results.

| Instance | Shared 3D objective | Curvature / lift / all preparation (s) | Lift evaluations | Planar allowance (s) |
|---|---:|---:|---:|---:|
| B_1 | 3.236005906e-6 | 0.030 / 6.460 / 6.493 | 4086 | 2.095168 |
| C_1 | 1.126022057e-5 | 0.052 / 3.330 / 3.385 | 1503 | 3.960059 |
| D_1 | 3.808594179e-5 | 0.029 / 1.106 / 1.137 | 783 | 5.308789 |

| Instance | Bounds final | Penalty final | Penalty change | Gain vs incumbent, bounds / penalty | Total time (s), bounds / penalty |
|---|---:|---:|---:|---:|---:|
| B_1 | 3.658328976e-6 | 3.698352562e-6 | +1.0940% | 1.8934% / 0.8201% | 9.974 / 7.897 |
| C_1 | 1.262654234e-5 | 1.258180491e-5 | −0.3543% | 1.3218% / 1.6714% | 7.578 / 6.039 |
| D_1 | 4.272831871e-5 | 4.271126788e-5 | −0.0399% | 0.9187% / 0.9582% | 3.287 / 2.581 |

| Instance | Arm | Height energy after first → second solve | Stage times (s) | Evaluations | Stage objective changes |
|---|---|---:|---:|---:|---:|
| B_1 | Bounds | 5.60e-5 → 3.54e-5 | 0.690 / 0.699 / 2.088 | 484 / 461 / 1060 | −25.833% / −28.529% / −12.817% |
| B_1 | Penalty | 3.84e-6 → 6.90e-13 | 0.691 / 0.697 / 0.013 | 407 / 396 / 3 | −21.370% / −26.054% / <0.001% decrease |
| C_1 | Bounds | 1.77e-4 → 9.11e-5 | 1.312 / 1.319 / 1.559 | 611 / 627 / 517 | −18.782% / −23.618% / −9.376% |
| C_1 | Penalty | 2.31e-5 → 7.48e-14 | 1.308 / 1.321 / 0.021 | 489 / 474 / 3 | −12.702% / −31.309% / <0.001% decrease |
| D_1 | Bounds | 5.69e-4 → 1.48e-4 | 0.753 / 0.719 / 0.676 | 553 / 551 / 350 | −16.006% / −16.816% / −2.889% |
| D_1 | Penalty | 8.03e-5 → 3.25e-16 | 0.825 / 0.606 / 0.010 | 537 / 393 / 2 | −11.911% / −31.001% / 0% |

The penalty won C_1 and D_1 and lost B_1 in both passes. Its B_1 10 s deficit ranged from 0.594% to 1.094% across the two fresh lifts. Its C_1 5 s advantage ranged from 0.308% to 0.347% over shrinking bounds. The C_1 10 s and D_1 5 s and 10 s gaps were stable at the displayed precision. The advantage depends on the instance and budget. Shrinking height bounds remains the default recovery method, and the graph penalty remains a standalone experiment.

## Verification

The tests check central differences for both supported losses, the curvature identity and sign at both weights, invalid-scale fallback, the matched schedule and bounds, and rejection of a seed whose score misses its cutoff. All 85 tests passed. An independent edge-array recomputation on B_1, C_1 and D_1 reproduced the recorded gamma values, and the curvature identity agreed with numerical probes to within 0.153% relative error. Gamma took 0.43–0.66 ms in the second pass. All 36 trials across both passes finished on time. Saved solutions passed the course feasibility and objective checks and achieved the reported retained score. The smallest observed deadline margin was 26 ms.

## Reproduce

Use the project environment and the previously saved input archives. Choose a fresh output directory.

```bash
source experiments/polish/lbfgsb_polish/environment.sh
starts=results/patch-escape-e0e83fe/incumbents
output=results/graph-height-penalty-repeat
run_python -m unittest discover -s tests -v
run_python -m experiments.graph_height_penalty.benchmark "$starts" "$output/isolated" \
  --saved-lifts results/dimension-lifting-e0e83fe
run_python -m experiments.graph_height_penalty.benchmark "$starts" "$output/complete" --complete
```

`trials.csv` records original, lifted, dropped, polished, and retained objectives. `stages.csv` records seed and final penalized and unpenalized objectives, height energy and peak height, wall time, and evaluation counts. Positive-stage counts are joint objective and gradient calls, with the seed score recorded separately. Planar-stage counts include the seed score and objective calls inside L-BFGS-B. Final validation counts toward total runtime. The saved NPZ files contain the retained, feasible planar solutions. The complete run also saves the shared lifted configurations and `preparation.csv` with curvature and lifting diagnostics.
