# Two-height dimension lifting

This experiment compares the reviewed 3D escape with a 4D escape from the same archived planar layout. Both arms use the full unweighted course distance objective, fix the anchors and constrain each free horizontal coordinate to [0, 1]. The 4D arm is available through this experiment's entry point. The combined solver continues to dispatch to its reviewed 3D policy.

## Seed and recovery

Both arms form the same grounded height Hessian at the planar incumbent and request its three lowest eigenpairs. Both use the reviewed signed finite-difference verification and cusp checks. The control uses the first verified downhill mode. The 4D arm takes the first verified mode and the next verified, linearly independent mode in eigenvalue order. Each supplies one height coordinate. It reports an unavailable pair and retains the planar input if fewer than two suitable modes finish within the cutoff.

The 4D arm computes the control's finite downhill seed within its own clock. It splits that seed's squared free-node height norm equally across the two unit modes. This matches RMS radial displacement per free node. Individual vertex displacements can differ. A common scale enforces the height box. A joint seed must strictly decrease the actual lifted objective before optimization. If necessary, both amplitudes are halved together using the reviewed limit of 16 attempts. The archive records the realized norms.

L-BFGS-B bounds each extra coordinate to ±0.25. The maximum permitted radial displacement per vertex is therefore 0.353553 in 4D, compared with 0.25 in 3D. After bounded optimization, the reviewed recovery uses the largest absolute height component as h. It rescales both axes together, reoptimizes at h/2 and h/8, then drops both heights and polishes in the plane. Only a feasible planar improvement validated with the official objective before cutoff can replace the saved incumbent.

## Reproduce

The three bundled NPZ inputs are byte copies from the `research/trust-guided-lifting` tag at `experiments/trust_guided_lifting/incumbents/`. They are the converged graph-patch escape incumbents. Each trial verifies their stored scores and feasibility. Run from the repository root on Linux with the project requirements installed in `.venv`. Select an available logical CPU with `POLISH_CPU` (default 2), and reserve it for the six sequential calls.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
source experiments/lbfgsb_polish/environment.sh
run_python -m unittest discover -s tests -p test_dimension_lifting_4d.py -v
run_python -m experiments.dimension_lifting_4d.benchmark results/dimension-lifting-4d-reproduction
```

Use a fresh output directory. The fixed order is B_1 (3D, 4D), C_1 (4D, 3D), D_1 (3D, 4D), with one 10-second wall-clock allowance per escape. The shared deadline includes setup and validation, a curvature cap of 2 seconds, 65% of the post-curvature work window for initial seeding and bounded optimization, and the reviewed recovery and return reserves. Problem loading, checking archived inputs, and writing results are outside the clock. Elapsed wall time and calling-thread CPU time cover the whole escape. Wall-clock cutoffs can change evaluation counts across machines.

The output contains the environment and input hashes, one JSON record per arm with stage scores, runtimes and stopping reasons, and the seed, bounded solution and retained planar coordinates for every successful lift. Unavailable seeds are explicitly recorded and the retained coordinates are always saved.

The six measured trials, including the per-stage scores and saved coordinates, are in the [pilot report](../../docs/benchmarks/dimension-lifting-4d/REPORT.md).

The recovery-only follow-up starts from those archived bounded layouts and tests sequential removal of the two height coordinates. [Protocol and reproduction](SEQUENTIAL_RECOVERY.md) · [Results and stage traces](../../docs/benchmarks/sequential-height-recovery/REPORT.md)
