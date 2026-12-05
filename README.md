# Sensor-network localization

**Optimization 67731 · Mid-semester project · Topic 4**

Given a sparse graph of noisy distance measurements and a few anchors with known positions, where should the remaining sensors lie? We estimate their coordinates in the unit square by minimizing the mean loss of the measured distance residuals while keeping the anchors fixed. The public instances use squared loss for family A and Huber loss for families B–D, where some distances are corrupted. [Project handout](Project_handout.pdf) · [Problem and scoring](course_package/README.md)

[Algorithm overview](docs/ALGORITHM_OVERVIEW.md) · [Benchmark report](docs/benchmarks/final-4944b15/REPORT.md) · [Interactive viewers](docs/viewers/README.md) · [Team research index](https://github.com/amit-alper/Convex-Optimization-Mid-Project-/blob/feature/team-integration/docs/research/team-integration.md) · [Development guide](docs/DEVELOPMENT.md)

## Reviewed solver

The course entry point on `main` is [gnc_v5_lbfgsb_combined_lifting.py](solvers/gnc_v5_lbfgsb_combined_lifting.py).

1. **Construct a planar layout.** Squared-loss instances use multidimensional scaling on graph shortest-path distances (MDS-MAP). On Huber instances, nearly collinear anchors lead to hop-count multidimensional scaling. Other anchor geometries use a harmonic embedding followed by a spreading step.
2. **Fit the measured distances.** On Huber instances, graduated non-convexity progressively downweights large residuals during the search. Weighted Levenberg–Marquardt and box-constrained L-BFGS-B then polish the layout against the official loss.
3. **Escape a planar local minimum.** On Huber instances, a verified direction of negative curvature can lift the free sensors into 3D while the anchors stay fixed. The solver optimizes there, reduces the height bound to one half and one eighth of the observed peak, then returns to the plane. It keeps the best feasible planar result. The 5-second route reserves time for a short lift. The 20-second route can attempt a second lift if enough time remains.

![Five recorded C_1 layouts showing the planar start, 3D lift, two height reductions and retained planar result](docs/figures/c1-lifting-recovery.png)

*One C_1 recovery, recorded during a 20-second diagnostic run. Color encodes sensor height. The [offline viewers](docs/viewers/README.md) let you rotate the lifted layout and follow its return to the plane.*

## Public benchmark

The archived benchmark at `4944b15` compared the combined solver with four controls on 12 public instances, at 5 and 20 seconds. All 120 calls returned valid official scores. The table gives the median percentage reduction in official objective across the 12 instances, relative to each control. [Per-instance measurements](docs/benchmarks/final-4944b15/per-instance.csv)

| Comparison solver | Median reduction at 5 s | Median reduction at 20 s |
| --- | ---: | ---: |
| MDS-MAP + projected gradient descent (course baseline) | 5.221% | 4.648% |
| Levenberg–Marquardt from the supplied start (course baseline) | 21.897% | 15.020% |
| Original GNC-v5 | 0.757% | 0.907% |
| GNC-v5 + L-BFGS-B, planar only | 0.700% | 0.907% |

![Per-instance reductions in official objective relative to the four controls at both budgets](docs/benchmarks/final-4944b15/plots/objective-improvement.png)

*Against the planar GNC-v5 + L-BFGS-B control, the combined solver improved all nine Huber cases and tied all three squared-loss cases at each budget under the course's 0.01% relative tolerance.* [Benchmark protocol and results](docs/benchmarks/final-4944b15/REPORT.md)

## Quick start

With Git and Python 3.12 on Linux or WSL, run one public Huber instance through the supplied course runner.

```sh
git clone --branch main https://github.com/amit-alper/Convex-Optimization-Mid-Project-.git
cd Convex-Optimization-Mid-Project-
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B course_package/test_solver.py solvers/gnc_v5_lbfgsb_combined_lifting.py --only B_1.npz --run short
```

The runner prints the status, wall time and projected objective. Use `--run long` for the 20-second budget. [Windows PowerShell setup](docs/DEVELOPMENT.md#windows-powershell) · [Benchmarking and tests](docs/DEVELOPMENT.md)

## Contributors

- **Amit Alper** implemented the MDS-MAP + PGD and Levenberg–Marquardt course baselines, organized the solver packages, and developed the graph, outlier-detection and trust studies on the shared research branch. [Graph and refinement studies](https://github.com/amit-alper/Convex-Optimization-Mid-Project-/blob/feature/team-integration/experiments/README.md)
- **Adi Yefroimsky** developed GNC-v5, including geometry-dependent initialization, weighted LM, robust continuation and the original planar polish. [GNC-v5 results](docs/gnc_v5-results.md)
- **Liam Lorenz** developed the shared benchmarking and visualization tools, L-BFGS-B polishing, and the curvature-guided lifting and recovery stages, and archived the combined solver evaluation. [Component experiments](docs/benchmarks/final-4944b15/references/INDEX.md)
