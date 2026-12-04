# Trust-guided height proposals

At a feasible planar incumbent, form the original grounded height Hessian `H = B.T @ diag(c) @ B / m` and the proposal Hessian `H_trust = B.T @ diag(t * c) @ B / m`. Here `B` contains the free-node columns of the measured-edge incidence matrix, `c` contains the original height-curvature coefficients, and `t = edge_trust(param)` uses the fixed graph-only ensemble. Anchors stay at zero height. The weighted matrix uses the same treatment of coincident edges as the original.

Both Hessians propose their three lowest algebraic modes. Evaluate each mode's Rayleigh quotient on `H` and use the reviewed centered finite differences of the original lifted objective to verify negative curvature. A seed must also lower the original lifted objective at finite height. Directions are scaled to the same maximum absolute height in each comparison.

## Fixed-work screen

The bundled B_1, C_1, and D_1 incumbents are the converged layouts from the graph-patch escape archive `results/patch-escape-e0e83fe/incumbents`. The saved projected gradient norms are below `1e-10`. The screen checks raw feasibility and exact agreement with the saved course score before generating directions. It evaluates three modes per Hessian at the reviewed starting peak `h0 = min(0.01, 0.2 * median(dist))`, half that peak, and one quarter of it. The eigensolver configuration and work cap are the same for both Hessians. [Source experiment](../../docs/research/graph-patch-escape.md)

The table reports the best reduction in the original lifted objective from each pool as a percentage of the common planar incumbent.

| Instance | `h0` | `h0`, original / trust | `h0/2`, original / trust | `h0/4`, original / trust |
| --- | ---: | ---: | ---: | ---: |
| B_1 | 0.00276837 | 0.021210% / **0.037401%** | 0.008024% / **0.011649%** | 0.002718% / **0.003131%** |
| C_1 | 0.00522100 | **0.011125%** / 0.010860% | 0.003748% / **0.003761%** | 0.001269% / **0.001276%** |
| D_1 | 0.00866764 | **0.017132%** / 0.016223% | **0.006565%** / 0.006070% | **0.001991%** / 0.001913% |

All 18 directions passed the original curvature verification. At full peak, one D_1 trust proposal increased the original objective despite its verified negative curvature. All other direction and peak combinations descended. B_1 had the largest trust gain at equal peak height. [Raw screen](screening.csv)

## Matched lifting and recovery

Both arms start from the same saved incumbent. The original arm uses the reviewed single lift. The treatment verifies the original modes first, then computes graph trust and analyzes the weighted Hessian within the same curvature cutoff. It selects a trust seed only if a completed comparison at `h0` beats the incumbent and every eligible original seed at that height. Otherwise it uses the original direction selection and height backtracking. All accepted seeds use the existing unweighted 3D optimizer, gradual height continuation, and timed course validation of the retained planar point.

| Escape window | Curvature cap | Share of post-curvature work for the initial 3D solve | Planar recovery |
| --- | ---: | ---: | --- |
| 1.5 s | 0.10 s | 45% | Fused L-BFGS-B |
| 10 s | 2 s | 65% | Separate objective and gradient L-BFGS-B |

Trust computation, the additional eigensolve, and matched seed checks consume the treatment's curvature window and count toward its escape runtime. If the extra work reaches the cutoff, the already screened original directions remain available on the remaining clock. Each matched pair uses seed 0 and a fresh clock per arm. Two repeats reverse the order. `trials.csv` records the selected source, escape runtime, and official retained score. `stages.jsonl` records the lifting and recovery details, and the NPZ files save the returned planar coordinates and scores.

## Reproduce

Run from the repository root with the pinned dependencies in `.venv`. The environment script uses one numerical-library thread and an available logical CPU selected by `POLISH_CPU`.

```bash
source experiments/lbfgsb_polish/environment.sh
run_python -m unittest discover -s tests -p test_trust_guided_lifting.py -v
run_python -m experiments.trust_guided_lifting.benchmark screen results/trust-guided-screen.csv
run_python -m experiments.trust_guided_lifting.benchmark plan
```

After approval to measure, run the paired trials with a new output directory.

```bash
run_python -m experiments.trust_guided_lifting.benchmark timed results/trust-guided-lifting \
  --run both --repeats 2
```
