# Short-lifting budget allocation protocol

Archived from `01684ee`. The commands use that experiment checkout.

This experiment starts from `7b1266e` and varies the reserved escape time under the official 5-second limit. Each arm starts a fresh upstream run, so the comparison measures how the escape budget trades off against the quality of its own incumbent. The control uses the existing short-lifting entry point and its default allocation.

| Arm | Upstream cutoff from solver start | Escape cap |
|---|---:|---:|
| 1.0 s | 3.25 s | 1.00 s |
| 1.5 s control | 2.75 s | 1.50 s |
| 2.0 s | 2.25 s | 2.00 s |

Every arm has the same 4.25-second internal deadline. An early handoff keeps the selected escape cap and a late handoff can shorten it. Setup counts toward that cap. The curvature analysis retains its 100 ms cap, and the lift uses up to 45% of the working time remaining after curvature. Recovery keeps the `h/2` and `h/8` cutoffs at 20% and 40% of the recovery window, leaving at least 60% for zero-height planar recovery. The final 15 ms is reserved for feasibility and objective validation. The mathematical methods, fused planar evaluator, and incumbent retention rules are shared by all arms.

## Measurement

Run B_1, C_1 and D_1 sequentially on one logical CPU and one numerical-library thread. Each trial uses seed 0. The default six repeats cover all six arm orders for each instance by rotating a forward sequence and its reverse. Each pass records 54 trials. Compare outcomes within each instance and repeat, using the 1.5-second result as the control.

- The diagnostics pass records the upstream time and exact course objective at handoff, the actual escape cap, escape gain over that incumbent, and setup, curvature, lift, height-reduction, planar recovery and validation times. It scores the returned point with the course scoring function after timing the solver.
- The official pass measures the actual `solver(param, max_time)` entry points in the course runner and records their graded objectives, elapsed times and status. Each pass generates fresh incumbents. The stage timings describe the diagnostics calls.

Both CSVs include the selected and effective timing information available from the pass, execution order, raw-return feasibility, and the checkout revision. Missing or skipped stages leave blank timing fields. Deadline compliance is reported against both the 5-second course limit and the 4.25-second internal deadline.

## Reproduce

From the repository root with `.venv` and the project requirements installed, use the shared single-thread environment. Set `POLISH_CPU` to an available logical CPU if needed.

```bash
source experiments/lbfgsb_polish/environment.sh
run_python -m unittest discover -s tests -v
```

After the concurrent timing work has finished, run these commands sequentially from the same environment.

```bash
out=results/short-budget-allocation
run_python -m experiments.short_budget_allocation.benchmark "$out/diagnostics.csv" --mode diagnostics
run_python -m experiments.short_budget_allocation.benchmark "$out/official.csv" --mode official
```

## Measured results

The runs at `74530a4` support keeping 1.5 seconds as the single general allocation by official course scoring. The report includes the per-instance medians, variation across arm orders, paired outcomes and stage timings. [Findings and raw measurements](short-allocation.md)
