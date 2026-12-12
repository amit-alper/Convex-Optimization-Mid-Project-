# Temporary dimension lifting

## Method

At a planar incumbent, let `l` be the current edge length and `r = l - d` the residual. A height difference `t` changes the length to `sqrt(l² + t²)`. The zero-height Hessian for the mean loss is `B_freeᵀ diag(ρ′(r) / l) B_free / m`, where `B_free` is the measured-edge incidence matrix with anchor columns removed and `m` is the edge count. Grounding keeps anchor heights at zero and retains their contributions to free-node diagonals.

A coincident edge with zero target distance contributes a coefficient of one. A coincident edge with nonzero target distance has a cusp in the height direction. The smooth Hessian omits that edge, and the finite-difference check skips directions that separate its endpoints. The 3D gradient uses zero as the direction at zero edge length.

Each trial probes the three smallest algebraic eigenvalues and checks the Rayleigh quotients against centered differences of the full objective. It allows up to 2 s for curvature. The lowest verified negative mode seeds a small height displacement, shortened until the full lifted objective decreases. SciPy L-BFGS-B uses the analytical 3D gradient, the original planar box, heights in `[-0.25, 0.25]`, and fixed anchors. Seeding and 3D optimization receive 65% of the time remaining after curvature. The last stage drops height and polishes the planar point with the reviewed L-BFGS-B implementation. The trial retains the best feasible planar score among the incumbent, the dropped point, and the polished point.

## Results

B_1, C_1, and D_1 each had three verified negative modes. The maximum relative discrepancy between their nine Rayleigh quotients and the full-objective differences was 0.0225%. The archived incumbents had zero coincident edges on these instances.

| Instance | Three smallest eigenvalues | Finite-difference curvature, lowest mode |
|---|---|---:|
| B_1 | −3.020428e−4, −2.845266e−4, −2.336684e−4 | −3.020042e−4 |
| C_1 | −1.417885e−4, −1.274726e−4, −1.091417e−4 | −1.417840e−4 |
| D_1 | −2.824176e−4, −2.216244e−4, −2.191177e−4 | −2.824132e−4 |

| Instance | Incumbent | Lifted objective | Immediately after dropping height | After planar polish | Retained planar objective |
|---|---:|---:|---:|---:|---:|
| B_1 | 3.728933010e−6 | 3.235951611e−6 | 5.160536903e−6 | 3.769333790e−6 | 3.728933010e−6 |
| C_1 | 1.279567216e−5 | 1.126022057e−5 | 1.580030575e−5 | 1.270409020e−5 | 1.270409020e−5 |
| D_1 | 4.312450608e−5 | 3.808594179e−5 | 5.129808099e−5 | 4.297220318e−5 | 4.297220318e−5 |

Dropping height produced planar objectives 18.95–38.39% above the incumbents. Planar polishing recovered improved solutions on C_1 and D_1. On B_1 the 3D stage reached its time cutoff, and its polished planar objective remained 1.083% above the incumbent.

| Instance | Continued L-BFGS-B gain | Unstructured gain, median [min, max] | Graph-patch gain, median [min, max] | Lifting gain |
|---|---:|---:|---:|---:|
| B_1 | 0% | 0.04738% [0.00939%, 0.05901%] | 0.05064% [0.00770%, 0.05209%] | 0% |
| C_1 | 0% | 0.01483% [0.00566%, 0.01585%] | 0.01732% [0.00643%, 0.05653%] | **0.71573%** |
| D_1 | 0% | 0.02454% [0.01485%, 0.11912%] | 0.04315% [0.00634%, 0.04355%] | **0.35317%** |

The perturbation results are the existing three-seed trials at 10 s. Lifting and continuation each used one run per instance on the exact same saved incumbents, with a fixed eigensolver seed for lifting. The six new trials ran sequentially on logical CPU 2 with one math-library thread. All returned within 10 s.

| Instance | Curvature | Lift | Drop and planar polish | Total |
|---|---:|---:|---:|---:|
| B_1 | 0.037 s | 6.458 s | 1.522 s | 8.019 s |
| C_1 | 0.047 s | 3.224 s | 2.731 s | 6.004 s |
| D_1 | 0.029 s | 1.068 s | 1.692 s | 2.792 s |

Total runtime includes model setup. Continued L-BFGS-B finished in 0.011–0.018 s and retained the original scores. The peak absolute heights reached in the best lifted points were 0.0525, 0.0732, and 0.0804 on B_1, C_1, and D_1.

All 69 tests passed. The numerical tests cover the 3D gradient and grounded height Hessian under both losses, exact collisions, and planar incumbent retention. A separate check rescored the saved points with the course objective and recomputed all nine Rayleigh quotients directly from the edges.

## Reproduce

From the repository root with the project virtual environment and the local artifacts of the graph-patch experiment:

```bash
source experiments/polish/lbfgsb_polish/environment.sh
patch_results=results/patch-escape-e0e83fe
run_python -m unittest discover -s tests -p test_dimension_lifting.py -v
run_python -m experiments.lifting.dimension_lifting.benchmark "$patch_results/incumbents" \
  results/dimension-lifting-repeat --perturbations "$patch_results/trials.csv"
```

The benchmark writes the objective and phase timings to `trials.csv`, the spectral probes to `modes.csv`, and the comparison to `comparison.csv`. The NPZ files preserve retained planar positions, the lifted positions, and the height modes.
