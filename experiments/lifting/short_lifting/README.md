# Short dimension lifting

`solvers/final/short_lifting.py` enables the escape for planar Huber instances at the official 5-second limit. It runs the reviewed initialization, squared warmup, GNC, weighted LM and L-BFGS-B recipe from `33d13e4` against a 2.75-second upstream deadline. The escape takes the best feasible point from all upstream stages. Other instances and time limits use the ordinary recipe.

The short upstream and zero-height recovery use the reviewed fused planar evaluator, as does ordinary L-BFGS-B in the matched benchmark. The short solver passes the polisher into each call. Existing solver entry points retain their own evaluator selection.

## Allocation

The internal deadline stays at `0.85 × 5 = 4.25 s`. The escape can use up to 1.50 s from the handoff and ends by that internal deadline. An early handoff keeps the same cap. A late handoff shortens the escape window. The course deadline leaves a further 0.75 s for return overhead and operations that cannot be interrupted mid-call.

| Escape stage | Allocation rule | Example at a full handoff |
|---|---|---:|
| Setup and curvature | Charge model setup and the incumbent score, then allow up to 0.10 s for grounded height curvature and verified downhill direction | ~0.10 s |
| Lift and 3D optimization | Up to 45% of the work window left after curvature | ~0.62 s |
| Reduce height to `h/2` | First 20% of the recovery window | ~0.15 s |
| Reduce height to `h/8` | By 40% of the original recovery window | ~0.15 s |
| Zero-height planar recovery | Remaining recovery time with planar L-BFGS-B | ~0.46 s |
| Final validation | The last 15 ms of the escape window is reserved for feasibility and the official objective | 0.015 s |

The example assumes curvature uses its full cap and setup is negligible. Unused time flows into later stages through the absolute cutoffs. The escape uses the existing height Hessian, finite-difference verification, downhill seed, bounded 3D L-BFGS-B and gradual recovery schedule. Earlier measurements found that the improvement appeared during zero-height polishing, so the short schedule assigns 45% of post-curvature work to the lift and keeps at least 60% of recovery for zero height. The upstream point is retained unless a strictly better feasible planar point passes official scoring before the escape cap.

## Matched comparison

The benchmark captures the reserved upstream recipe once per instance and repeat. Each arm starts from a fresh copy of the same coordinates, with seed 0 and the same available escape window. The three arms run sequentially and rotate order across repeats. Model setup and final validation count toward each arm's time. The benchmark archives the incumbent and records the handoff time, method runtime, feasibility, objective and stage diagnostics in `trials.csv`. An overrun at handoff reduces the cap equally for all three arms.

Supply the planar convexification implementation as an importable adapter via `--convexification module:callable`. The callable accepts `(model, x, budget)` and runs from `x` using the supplied `budget.deadline`, `budget.expired()` or `budget.share(...)`. It can publish candidate coordinates with `budget.offer(x, tag)` and optionally return a final planar point. Publish improving candidates during the run so they can be retained if a later operation reaches the deadline. The adapter should charge all instance-specific setup to the supplied budget.

Run from the repository root with the project virtual environment and requirements installed. Set `POLISH_CPU` to an available logical CPU if CPU 2 is unavailable. Make the adapter importable on `PYTHONPATH` after sourcing the environment.

```bash
source experiments/polish/lbfgsb_polish/environment.sh

# Lightweight tests with synthetic instances and mocked timing.
run_python -m unittest discover -s tests -p test_short_lifting.py -v

# Run once the timing-sensitive experiments have finished.
run_python -m experiments.lifting.short_lifting.benchmark results/short-lifting-matched \
  --convexification my_convexification_adapter:escape --repeats 3

# End-to-end timing through the course runner, including upstream work.
run_python -m experiments.pipelines.benchmark \
  solvers/final/lbfgsb_polish.py solvers/final/short_lifting.py \
  --run short --output results/short-lifting-official.csv
```

The matched run covers the public planar Huber instances by default. Pass `--only B_1.npz C_1.npz D_1.npz` to restrict it to those three. The end-to-end run also covers the squared-loss instances and measures the complete solver against the unreserved ordinary baseline.

## Measured results

At `8465856`, short lifting won all 18 four-arm matched comparisons against the reviewed solver, ordinary L-BFGS-B and planar convexification. All matched and live returns met the internal deadline and were exactly feasible. The checkpoint includes per-trial results, stage timings, official-runner results and adapter provenance. [Results at `8465856`](measurements/separate/README.md)

With fused planar evaluation across all four arms at `f343a4b`, short lifting again won all 18 matched comparisons against each comparator. Its median objective reductions were 0.890% against the reviewed solver, 0.873% against ordinary L-BFGS-B and 0.708% against planar convexification. It also won all nine live comparisons against each comparator. Squared-loss coordinates matched the checkpoint exactly at both budgets and the integrated 20-second solver passed its live checks with identical source. [All-fused results and compatibility checks](measurements/fused/README.md)
