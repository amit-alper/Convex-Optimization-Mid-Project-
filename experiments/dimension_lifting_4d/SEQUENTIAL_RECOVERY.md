# Sequential recovery from archived bounded lifts

This recovery-only experiment compares two ways of removing height from the *same* archived 4D solution and uses the corresponding archived bounded 3D solution as a reference. Each arm starts with the common original feasible planar incumbent as its fallback. The inputs and the first pilot's six trials are preserved in the [original archive](../../docs/benchmarks/dimension-lifting-4d/REPORT.md).

## Fixed protocol

One trial per instance and arm uses 5 seconds wall time on one pinned logical CPU. B_1 runs simultaneous, sequential, reference. C_1 and D_1 cyclically rotate that order so each arm occupies each position once. There is no new lift, curvature computation or initialization.

- **Simultaneous and reference.** Use the reviewed positive-height stages with caps h/2 and h/8, where h is the archived layout's maximum absolute height component. Each stage has a nominal 0.985 seconds. Then remove all remaining height and use the reviewed planar polisher.
- **Sequential.** Take the uncentered SVD of the two free-node height columns and multiply the height block by its right singular vectors. Anchors stay at height zero and horizontal coordinates stay fixed during the rotation. Before reducing either dimension, require the official distance objective to agree to relative tolerance 1e-12. Use the rotation once. Over five nominal 0.394-second slots, (1) shrink the weaker axis to half its starting peak, (2) shrink it to one eighth, (3) drop it entirely and optimize the resulting 3D layout, (4) and (5) apply the reviewed h/2 and h/8 stages to the strong axis, taking h from the reoptimized 3D layout. During the first three slots the strong axis can move within ±0.25. Each stage starts a fresh bounded L-BFGS-B. The weak-axis stages use the reviewed analytic gradient with independent coordinate bounds.
- **Common planar finish.** The nominal lifted window is 1.970 seconds, with absolute stage cutoffs. Early lifted convergence can release time to later lifted stages. The zero-height stage scores the unchanged horizontal projection, then gives its planar L-BFGS-B call a fresh cap of 3.000 seconds or the time remaining before validation, whichever is smaller. Early convergence ends the call. There are two 15 ms reserves within the 5 seconds for the planar transition and official validation. The log records the actual cap and measured runtime independently. The original incumbent wins ties. An infeasible or late improvement cannot replace it.

All recovery work, including SVD and the pre/post rotation scores, is inside the arm clock. Loading the layouts, preparing the common graph model, archiving states and independently checking the archive are outside. The source manifest and official objective are checked before running. Each stage records its incoming, reduced seed and optimized scores, runtime and evaluation counts. Lifted evaluations are fused value-and-gradient calls. Separate course scores include stage seed checks, setup and final validation. Planar polishing reports its own separate score and gradient counts.

## Reproduce or inspect

From the repository root on Linux with the pinned requirements in `.venv`, reserve an available CPU with `POLISH_CPU` (default 2). To inspect the published results without running an optimizer, use the final command and the published archive path.

```bash
source experiments/lbfgsb_polish/environment.sh
run_python -m unittest discover -s tests -p test_sequential_height_recovery.py -v
run_python -m experiments.dimension_lifting_4d.recovery_benchmark run results/sequential-recovery-reproduction
run_python -m experiments.dimension_lifting_4d.recovery_benchmark verify docs/benchmarks/sequential-height-recovery
```

The run requires a fresh output directory. It saves every reduced seed, optimized stage endpoint and retained planar layout plus full-precision JSON records and environment metadata.

The [recovery report](../../docs/benchmarks/sequential-height-recovery/REPORT.md) includes the objectives at every dimension change and the limitations of this comparison.
