# Sensor Network Localization — What We Built and Why It Works

**Optimization 67731 · Team algorithm overview**

This document describes the combined solver reviewed at commit [`4944b15`](https://github.com/amit-alper/Convex-Optimization-Mid-Project-/commit/4944b15) and the experiments that led to it. It explains the ideas behind the algorithm. The [developer guide](../README.md#quick-start) covers the shared tools, and the [final benchmark report](benchmarks/final-4944b15/REPORT.md) provides the complete results. The final team submission remains subject to coordination among the team members.

**Start with the [interactive visualization guide](viewers/README.md).** The guide lists 12 offline viewers, explains playback, and shows where each stage begins in the recordings. The versioned viewer bundle is prepared for a future release.

**Recommended reading path.** Read the [one-minute overview](#1-the-idea-in-one-minute), then look at the [rotation illustration](#5-dimension-lifting--what-happens-when-we-add-another-dimension) and the [recorded C_1 recovery](#6-the-critical-step-how-do-we-return-to-the-plane). Finish with the [benchmark results](#9-how-much-did-we-actually-improve). Sections 2–4 explain the loss and the local solvers if you want more background.

## 1. The idea in one minute

Our solver uses geometric initialization and robust optimization to find a reasonable sensor layout, improves it through local optimization, and then attempts to escape the region to which it has converged. The central addition is an escape from that layout. **We temporarily lift the network into three dimensions, select the lifting direction using the curvature of the objective, and gradually bring the network back into the plane.** If lifting fails to improve the solution, we retain the previous planar solution. With the longer time budget, we can attempt a second lift.

On the 12 public instances, the combined solver beat both original GNC-v5 and the L-BFGS-B-only variant on all nine Huber instances at both 5 and 20 seconds. It tied both variants on the three squared-loss instances under the course’s 0.01% relative tolerance. All 120 runs in the final five-solver comparison completed successfully within their official time budgets.

## 2. What problem are we solving?

Each node in the graph is a sensor, and each edge represents a measured distance between two sensors. Most positions are unknown; a few sensors are anchors whose positions are known and fixed. The measurements are sparse, noisy, and sometimes severely corrupted. We seek planar sensor positions inside the box $[0,1]^2$ that agree with the measurements as closely as possible.

For each edge, define the residual $r_{ij}=\|x_i-x_j\|_2-d_{ij}$, where $d_{ij}$ is the measured distance. The objective is

```math
F_2(X)=\frac{1}{m}\sum_{(i,j)\in E}\rho(r_{ij}),\qquad m=|E|.
```

The cleaner instances use squared loss, $\rho(r)=r^2/2$. Instances with outliers use [Huber’s loss](https://doi.org/10.1214/aoms/1177703732), which is quadratic near zero and linear for large residuals. This limits the influence of a severely corrupted measurement on the gradient.

Although Huber loss is convex as a function of the residual, the objective is not convex as a function of the sensor positions. For example, two anchors on a line can admit two reflected sensor positions that both match the measured distances, while a point between them can have higher loss. In a larger network, distorted or folded layouts may be difficult to repair using local movements. Moreover, a low distance-fitting objective does not necessarily imply accurate recovery of the ground-truth positions, which are unavailable to us.

## 3. The foundation: Amit's baselines and Adi's solver

Amit implemented the team’s course baselines using established methods. One combines multidimensional scaling (MDS-MAP) with projected gradient descent (PGD). The other runs Levenberg–Marquardt (LM) from the supplied initial point. Adi’s GNC-v5 pipeline builds on data-dependent initialization and graduated non-convexity (GNC). It remains the foundation of the combined solver.

| Component | Intuition and role |
| --- | --- |
| MDS-MAP | Estimates missing distances using shortest paths in the graph and reconstructs coordinates. Used for squared-loss instances. |
| Hop-count MDS | When anchors are nearly collinear, distance estimates based on the number of graph edges provide a starting point that does not directly depend on every noisy measurement. |
| Harmonic initialization + Spread | Anchors pull sensors toward weighted averages of neighboring positions. Spread counteracts shrinkage using robust measured-edge weights and one-sided repulsion between unmeasured two-hop pairs. |
| GNC | Starts with a loss regime closer to squared loss and gradually reduces the influence of large residuals, warm-starting each stage from the previous solution. |
| Weighted LM | Linearizes the residuals and computes a step by solving sparse damped normal equations. |
| PCG | Approximately solves the sparse linear system inside each LM iteration. |

On Huber instances, initialization is followed by up to five LM iterations using squared loss, then GNC with the Geman–McClure family and scale $c=2\delta$. As the continuation parameter $\mu$ decreases, the weight $w=(\mu c^2/(\mu c^2+r^2))^2$ decreases for large residuals. These weights steer the search while the official objective continues to score every measured edge. Finally, weighted LM polishes the solution using the official loss (Huber or squared). The step equation is

```math
(J^TWJ+\lambda D)p=-J^TWr,\qquad D=\operatorname{diag}(J^TWJ),
```

Here $p$ is the step on the free coordinates, and the implementation applies a numerical floor to the damping diagonal. It solves for $p$ with preconditioned conjugate gradients (PCG), using one 2×2 block-Jacobi block per free sensor. Trial coordinates are projected into the box. During GNC and LM, local trial acceptance is based on decreasing the quadratic cost with fixed weights; independently, the solver retains the best solution according to the official loss. In the original version, the final stage is Barzilai–Borwein projected gradient descent (BB-PGD).

Initialization depends on the loss type and anchor geometry, not on the instance name. For Huber instances, hop-count MDS is used when the ratio of the smaller to the larger singular value of the centered anchor positions is at most 0.1; otherwise, harmonic initialization followed by Spread is used. Squared-loss instances skip the additional squared-loss warm-up and GNC.

![Historical C_1 layouts at 20 seconds, showing the supplied positions, the two baselines and GNC-v5](figures/gnc_v5-vs-baselines-C_1-long.png)

*In this earlier baseline comparison, GNC-v5 preserves the C_1 layout around the hole more clearly. The figure illustrates the upstream geometry. The final combined benchmark appears in [Section 9](#9-how-much-did-we-actually-improve).*

The team’s MDS-MAP start follows Shang, Ruml, Zhang, and Fromherz. The robust continuation adapts the Geman–McClure version of GNC described by Yang, Antonante, Tzoumas, and Carlone. [MDS-MAP reference, 2003](../papers/Localization%20from%20Mere%20Connectivity.pdf) · [GNC reference, 2020](https://arxiv.org/abs/1909.08605) · [Team implementation](../solvers/gnc_v5.py)

On larger graphs, the hop-count initializer uses Landmark MDS from Vin de Silva and Joshua B. Tenenbaum. It embeds the landmarks with classical MDS and places the remaining sensors using their hop-count distances to those landmarks. [*Global Versus Local Methods in Nonlinear Dimensionality Reduction*, NIPS 2002, §3.1](https://proceedings.neurips.cc/paper_files/paper/2002/file/5d6646aad9bcc0be55b2c82f69750387-Paper.pdf#page=6)

## 4. What we discovered: faster convergence is not enough

Profiling GNC-v5 revealed that, under the longer time budget, BB-PGD continued working long after most of the improvement had already been achieved. We therefore replaced only this final polishing stage with **L-BFGS-B**.

The intuition is that, in a long and narrow valley, gradient-only steps can zigzag between the steep sides. Quasi-Newton methods use a history of gradients to estimate how curvature varies across directions. L-BFGS-B does this with limited memory and handles box constraints directly. We used SciPy's implementation with our analytical gradient.

In the final benchmark, the median 20-second-budget runtime was 17.003 seconds for original GNC-v5 at `3153ccd` and 5.537 seconds for GNC-v5 with L-BFGS-B at `4944b15`. These are independent end-to-end calls. Each pipeline produced its own starting point for polishing, and the revisions also differ in their deadline handling.

The isolated experiment compared polishers from identical saved positions and with equal allocations. With 15 seconds available, L-BFGS-B returned in 0.65–1.07 seconds while BB-PGD used 14.19–15.00 seconds. Across the 1- and 15-second tests, L-BFGS-B improved B_1 by about 0.15–0.16% over BB-PGD and tied C_1 and D_1 within the course tolerance. The 60-second C_1 experiment found negligible gains from extending local polishing.

This was the turning point of our research. **The next goal was to find a better valley.**

[Byrd, Lu, Nocedal, and Zhu, 1995 — A Limited Memory Algorithm for Bound Constrained Optimization](https://doi.org/10.1137/0916069) · [Polishing experiment](benchmarks/final-4944b15/references/lbfgsb-polish.md)

## 5. Dimension lifting — what happens when we add another dimension?

Imagine two anchors on a straight line and a sensor on one side of that line. To move the sensor to the other side while preserving its distances to both anchors, a planar path would have to pass through a region where those distances are distorted. In three dimensions, however, the sensor can rotate around the axis connecting the anchors, like a page turning around its binding, without changing either distance. The illustration shows how adding a dimension can remove a geometric obstacle. With many edges, a rotation that preserves two distances can change others.

![Two fixed anchors lie on the rotation axis, and a sensor follows a semicircle above the plane between its start and its reflection](figures/two-anchor-rotation.png)

Place the anchors at $A=(a,0,0)$ and $B=(b,0,0)$ in a local coordinate system. A sensor at fixed axial coordinate $s$ and radius $r>0$ follows $P(\theta)=(s,r\cos\theta,r\sin\theta)$ for $0\leq\theta\leq\pi$. The two distances remain fixed at every angle.

```math
\|P(\theta)-A\|^2=(s-a)^2+r^2,\qquad
\|P(\theta)-B\|^2=(s-b)^2+r^2.
```

The first and last positions lie at height zero on opposite sides of the axis. The middle position lies directly above it. The figure places the axis at $y=0.50$ in solver coordinates and uses radius $r=0.20$. Its endpoints $(0.45,0.70,0)$ and $(0.45,0.30,0)$ lie inside the horizontal box, and its peak height of $0.20$ is below the solver’s $0.25$ bound.

We add a height coordinate $z_i$ to each free sensor, keeping the anchors at zero height and the horizontal coordinates inside their original box. The same distance loss now uses three-dimensional lengths.

```math
F_3(X,z)=\frac{1}{m}\sum_{(i,j)\in E}\rho\left(\sqrt{\|x_i-x_j\|^2+(z_i-z_j)^2}-d_{ij}\right).
```

The initial height bound is $|z_i|\leq 0.25$. Every planar solution is also feasible for the lifted problem because $F_3(X,0)=F_2(X)$. Improvement counts only after recovery yields a feasible planar solution with a lower official objective.

Criscitiello, McRae, Rebjock, and Boumal study **squared-distance stress** (*s-stress*), which squares the error between squared distances. With exact measurements on a complete graph and a sufficiently large lifted dimension, their theorem shows that every second-order critical point is a global minimizer. A separate result gives a high-probability guarantee for Gaussian ground truth. The claim that one extra dimension suffices remains a conjecture even in the complete-graph setting. Our solver uses a 3D distance-loss heuristic on sparse, noisy data with fixed anchors and box constraints. The curvature test identifies local descent at the current planar point, and the global guarantee does not extend to this solver. [Criscitiello et al., 2026](https://link.springer.com/article/10.1007/s10107-026-02380-y)

### How do we decide which sensors to lift?

Starting at exactly zero height gives a zero gradient in the height directions for edges with positive length. We therefore need an initial perturbation. We can derive a useful direction directly from the objective.

Think of the edges as springs. If an edge is too short, separating its endpoints vertically lengthens it and helps. If it is too long, vertical separation makes the fit worse. We want a height pattern whose benefit on compressed edges outweighs its harm on stretched edges.

For an edge with planar length $\ell>0$ and height difference $u$, let $s(u)=\sqrt{\ell^2+u^2}$. Then $s'(0)=0$ and $s''(0)=1/\ell$. The chain rule gives the second derivative of the edge loss at zero height.

```math
\left.\frac{d^2}{du^2}\rho(\sqrt{\ell^2+u^2}-d)\right|_{u=0}=\frac{\rho'(\ell-d)}{\ell}.
```

Define $c_{ij}=\rho'(r_{ij})/\ell_{ij}$. This coefficient is negative for a compressed edge and positive for a stretched edge. If $B$ is the incidence matrix with anchor columns removed, the height Hessian is

```math
H_z=\frac{1}{m}B^T\operatorname{diag}(c)B.
```

This is a **grounded signed graph Laplacian**. Its edge weights may be positive or negative, and the anchor heights are fixed at zero. If we find a vector $v$ such that $v^T H_z v \lt 0$, then, for a sufficiently small step and under the differentiability assumptions,

```math
F_3(X,tv)-F_2(X)=\tfrac12t^2v^TH_zv+o(t^2)<0.
```

In other words, we have discovered a descent direction that was unavailable to planar optimization. Each component of the vector describes a sensor's relative height. The implementation searches for up to three of the smallest eigenmodes. It checks the sign and accuracy of each Rayleigh quotient against a central finite difference of the objective. For coincident endpoints with a zero measured distance, the height coefficient is one. A coincident edge with a positive measured distance has a cusp, so the smooth matrix omits it and the verification rejects directions that separate its endpoints. A finite seed must also lower the lifted loss before 3D L-BFGS-B starts. If no verified direction or downhill seed is found in time, lifting is skipped.

[Lifting and curvature implementation](../solvers/optimizers/dimension_lifting.py)

## 6. The critical step: how do we return to the plane?

Suppose a sensor is at a horizontal distance of 0.3 from an anchor and has a height of 0.4. Their 3D distance is 0.5. If we immediately set the height to zero, that distance drops to 0.3. If we instead reduce the height to 0.2 and allow the sensor to move horizontally, we can preserve the distance of 0.5 by moving it to a horizontal distance of approximately 0.458. When the height reaches zero, the sensor can have the correct horizontal distance of 0.5.

This is the idea of **height continuation**. If $h$ is the maximum absolute height reached at the end of lifting, we tighten the height bounds to $h/2$, then $h/8$, and finally zero. Before each positive-height stage, we rescale *all heights by the same factor* if necessary to fit the new bound, without immediately changing the horizontal coordinates. We optimize again under the tighter bounds, allowing the network to compensate for the lost height. The final stage is planar L-BFGS-B.

The positive-height stages have cutoffs at 20% and 40% of the recovery window. The schedule reserves the final 60% for planar polishing. Gradual recovery beat abrupt recovery in all six recovery-only comparisons at 2 and 5 seconds, using identical saved 3D starts. It also won all three complete 10-second comparisons, in which both arms were charged for preparing the shared lift. These were added budgets from saved planar incumbents.

![The C_1 planar incumbent, the 3D lift, both reduced-height configurations, and the retained planar result, with sensor height encoded by color](figures/c1-lifting-recovery.png)

*These are five actual snapshots from the first 20-second C_1 diagnostic attempt. The same view and height scale are used in every panel. The lifted loss increases as heights shrink in this example, while the final planar loss still improves from 1.2795672 × 10⁻⁵ to 1.2625025 × 10⁻⁵. The [viewer guide](viewers/README.md#recorded-stage-transitions) gives the timestamps for both attempts.*

Fang and O’Leary provide earlier context for relaxation across dimensions in Euclidean distance matrix completion. The signed-Laplacian seed and specific shrinking-bound schedule are the adaptations evaluated here. [Fang and O’Leary — Euclidean Distance Matrix Completion Problems](https://optimization-online.org/wp-content/uploads/2010/06/2647.pdf) · [Recovery implementation](../solvers/optimizers/height_recovery.py) · [Gradual recovery experiment](benchmarks/final-4944b15/references/height-continuation.md)

## 7. How does the solver decide what to run?

The combined solver uses one lifting mechanism with different policies for the loss type and available time. The 5-second route enables lifting for planar Huber inputs. It reserves time before initialization, so upstream stages run against a shorter deadline.

```mermaid
graph TD
    A["Input graph, distances, anchors and time budget"] --> POLICY{"Planar Huber input at 5 seconds?"}
    POLICY -->|Yes| SHORT["Reserve 1.50 s for escape and select fused planar evaluation"]
    POLICY -->|No| NORMAL["Use the full 85% upstream deadline and select separate evaluation"]
    SHORT --> B{"Huber loss?"}
    NORMAL --> B
    B -->|No| C["MDS-MAP"]
    B -->|Yes| D{"Anchor spread above 0.1?"}
    D -->|No| E["Hop-count MDS"]
    D -->|Yes| F["Harmonic initialization and Spread"]
    E --> G["Squared-loss LM warm-up and GNC"]
    F --> G
    G --> H["Weighted LM on the official loss"]
    C --> H
    H --> I["Planar L-BFGS-B"]
    I --> J["Best feasible planar incumbent"]
    J --> K{"Does the selected policy allow a lift with the remaining time?"}
    K -->|No| R["Return best planar incumbent"]
    K -->|Yes| L["Find and verify negative height curvature"]
    L -->|No downhill seed| R
    L -->|Verified seed| M["Bounded 3D L-BFGS-B"]
    M --> N["Tighten height bounds to h/2 and then h/8"]
    N --> O["Set height to zero and run planar L-BFGS-B"]
    O --> P{"Validated planar improvement?"}
    P -->|No| R
    P -->|Yes| Q["Update planar incumbent"]
    Q --> S{"First long-budget attempt with at least 2 s left?"}
    S -->|One repeat| L
    S -->|No| R
```

| Route | Time and optimization policy |
| --- | --- |
| Squared loss | MDS-MAP, weighted LM, L-BFGS-B, no lifting. |
| Huber, 5 s | Internal deadline of 4.25 seconds. The upstream deadline is 2.75 seconds, and the escape can use up to 1.50 seconds of actual remaining time. The entry gate requires at least 15 ms remaining. Curvature analysis is capped at 0.10 seconds; lifting receives 45% of the remaining work window after curvature analysis. Planar polishing uses fused evaluation. |
| Huber, 20 s | Internal deadline of 17 seconds. After the upstream pipeline, lifting starts if at least 2 seconds remain, with a 10-second cap per attempt and a 2-second curvature cap. Lifting receives 65% of the work window after curvature analysis. If the first lift improves the incumbent and at least 2 seconds remain, one further attempt recomputes curvature at the new incumbent. Planar polishing uses separate evaluation. |

Using 85% of the official budget and checking deadlines between operations provides a safety margin. Blocking numerical-library calls cannot be interrupted immediately, so this does not guarantee timely completion on every possible instance. After the entry gate, each attempt sets its optimization cutoff 15 ms before its cap to reserve time for final feasibility and objective validation. At exactly 15 ms remaining, the short-route entry gate passes with zero optimization time. Only a feasible planar candidate with a lower official objective can replace the incumbent, and validation must finish before the attempt’s cap. A failed second attempt leaves the first result available. Independent timed runs can still differ slightly because of timing variability.

[Combined solver entry point](../solvers/gnc_v5_lbfgsb_combined_lifting.py)

## 8. What else did we try, and what did we learn?

| Method | Why we tried it | Why it is not the default |
| --- | --- | --- |
| Graph patches / basin hopping | Rotating or reflecting connected groups preserves internal distances and lets us evaluate the objective change using only boundary edges. | Rigid patches scored strictly lower in 7 of 18 matched Huber pairs. At the course’s 0.01% tolerance the record was 5 wins, 8 ties, and 5 losses. [Experiment](research/graph-patch-escape.md) |
| Graph-height penalty | Penalizes height differences across edges instead of tightening height bounds. | C_1 and D_1 favored the penalty in the matched 10-second comparisons, while B_1 favored shrinking bounds. [Experiment](research/graph-height-penalty.md) |
| Planar convexification | Runs a continuation that weakens compressed-edge penalties while staying in 2D. | Helpful from the shortened upstream start. Short lifting scored better in all 18 comparisons sharing the same incumbent, time window, and fused evaluator. [Experiment](benchmarks/final-4944b15/references/short-lifting-fused.md) |
| Sparse LM reuse | Reuses sparse matrix structure. | Reduced fixed-work LM CPU time by 19.6–24.2%. Official-budget objectives were mixed. [Experiment](benchmarks/final-4944b15/references/sparse-reuse-exploratory.md) |

Wales and Doye’s basin hopping inspired the perturb-and-polish comparison. The connected patches and boundary scoring use this project’s graph. De Leeuw’s penalized full-dimensional scaling provides context for using penalties to reduce extra coordinates. The experiment here penalizes **differences** of heights on measured edges. [Wales and Doye, 1997](https://doye.chem.ox.ac.uk/abstracts/jpc97.html) · [de Leeuw, 2024](https://arxiv.org/abs/2407.16645)

The planar experiment is a **partial** convexification. It multiplies each negative-residual loss and its gradient by $\alpha$, using $0.25$, then $0.5$, then $1$. With $\alpha=0$, an edge’s contribution would be $\rho(\max(\|x_i-x_j\|_2-d_{ij},0))$. This is convex in the coordinates because the loss on the nonnegative half-line is convex and nondecreasing. It also assigns zero loss to edges that remain shorter than their measurements. At the tested positive values of $\alpha$, a compressed edge of length $\ell>0$ retains the negative tangential curvature term $\alpha\rho'(r)/\ell$. The intermediate problems therefore remain generally nonconvex. Setting $\alpha=1$ restores the official objective. Soares and Gomes provide related context through the convex relaxation in STRONG. The positive-weight continuation is the experiment evaluated here. [Soares and Gomes, STRONG](https://arxiv.org/abs/2110.00594)

We also accelerated planar objective and gradient evaluations by sharing displacement, distance, and residual computations (**fused evaluation**). Under fixed work, the numerical trajectories were identical, with 24.9–27.7% less CPU time per evaluation during initial polishing and 43.7–44.8% less during planar recovery. In the reviewed solver, fused planar polishing is enabled on the 5-second Huber route; the long-budget route retains separate evaluation. Both evaluators use the same objective and analytical gradient. [Fixed-work study](benchmarks/final-4944b15/references/fused-edge.md)

## 9. How much did we actually improve?

The final official benchmark of `4944b15`, archived at `dd4ba71`, ran five solvers on each of the 12 public instances at both budgets. It used seed 0, sequential execution on one logical CPU with one numerical-library thread, and recording disabled. Improvement means relative reduction in loss. Medians are computed over all 12 instances, including ties on family A where applicable. The tie tolerance is 0.01%.

| Control solver | Wins / ties / losses at each budget | Median gain, 5 s | Median gain, 20 s |
| --- | ---: | ---: | ---: |
| MDS-MAP + PGD | 9 / 3 / 0 | 5.221% | 4.648% |
| LM from x0 | 12 / 0 / 0 | 21.897% | 15.020% |
| Original GNC-v5 | 9 / 3 / 0 | 0.757% | 0.907% |
| GNC-v5 + L-BFGS-B | 9 / 3 / 0 | 0.700% | 0.907% |

Against GNC-v5 + L-BFGS-B, median gains at 5 and 20 seconds were 3.006% and 3.163% on B, 0.604% and 0.953% on C, and 0.717% and 0.860% on D. Family A tied. The combined solver’s median runtime was 4.223 and 15.665 seconds, with median peak resident memory of approximately 94 MiB at both budgets.

![Per-instance objective improvements of the combined solver relative to four controls at 5 and 20 seconds](benchmarks/final-4944b15/plots/objective-improvement.png)

*Positive values mean lower official loss. The gains over LM from the supplied start are much larger than those over the GNC variants.*

![Official runtime and peak resident memory for all five solvers at both budgets](benchmarks/final-4944b15/plots/runtime-memory.png)

*The L-BFGS-B-only control often finishes well before the 20-second deadline. The combined solver can use part of that time to escape and recover.*

The official runs are independent complete pipelines. The short-budget comparison with L-BFGS-B includes the time reservation and fusion as well as lifting. The long-budget comparison includes the first lift and the gated repeat. The matched component experiments share their starting points and budgets to isolate specific changes. Short lifting beat ordinary polishing and planar convexification in 18 of 18 matched comparisons against each. In the repeated-lift study, 20 of 27 matched pairs gained more than the course tolerance. Four pairs skipped the second attempt for lack of time. Of the 23 attempts that ran, 20 produced a material gain.

[Full benchmark report](benchmarks/final-4944b15/REPORT.md) · [Win/tie/loss figure](benchmarks/final-4944b15/plots/course-outcomes.png) · [Ablation studies and data](benchmarks/final-4944b15/references/INDEX.md)

These results are not proof of global optimality or generalization to the hidden instances. The official measurements use a single seed, and deadline-limited iterations can terminate at slightly different points in different runs. Separate correctness audits checked feasibility, deadlines, and incumbent retention. Even those checks cannot eliminate the risk of a blocking numerical operation overrunning the deadline on a larger instance.

## 10. See the algorithm in action

The 12 standalone HTML viewers replay 20 real diagnostic trajectories. The recording code at `d2540fb` is based on the earlier combined solver at `4f3fc51`. The bundle uses the independently reviewed playback fixes at `1029ce5`. Recording overhead affects the time available to the optimizer, so use the final benchmark for official timing and rankings.

[Open the offline viewer guide](viewers/README.md) · [View the recorded stage transitions](viewers/README.md#recorded-stage-transitions)

Start with one of these views.

| File | What to look for |
| --- | --- |
| `B_1-5s-comparison.html` | Compare GNC-v5, L-BFGS-B, and the combined solver. Watch when lifting changes the convergence trajectory. |
| `C_1-5s-comparison.html` | Rotate the camera during lifting and recovery. Observe the distinction between the 3D loss and the planar objective. |
| `B_3-second-lift.html` | Select Jump to stage → Attempt 2. In this diagnostic run, the second lift improved the first result by approximately 0.891%. |
| `C_1-20s-comparison.html` | A reported example where the second lift failed to improve the planar objective and the first incumbent was retained. |

The lifted chart uses distances in three dimensions. The planar chart uses the course objective, which grades the feasible 2D return. The recorder preserves both tracks so you can see whether progress in the lift survives recovery.

---

We began with a strong robust pipeline, freed time by replacing its final polishing method, investigated several escape mechanisms, found that curvature-guided lifting and gradual recovery worked consistently on the public instances, adapted the method to both official time budgets, and retained the best feasible planar solution throughout.
