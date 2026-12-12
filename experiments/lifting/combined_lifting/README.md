# Combined lifting solver

Use `solvers/final/combined_solver.py` with the course solver interface. The entry point delegates directly to the reviewed optimization stages.

- At 5 seconds, it delegates to the short-lifting solver from `7b1266e`. That solver reserves 1.5 seconds for its single planar Huber escape and uses fused evaluation for upstream and zero-height polishing.
- At the reviewed long budget, the first Huber escape uses the existing 10-second cap and allocation. The optional repeat from `eec46b8` starts only after a strictly better first result and with at least 2 seconds left on the same clock. It recomputes curvature and uses the same recovery and validation routines. The long route keeps its original separate objective and gradient evaluation. Use `solve(param, max_time, repeat_lift=False)` for the single-lift control.
- Squared-loss inputs use the unreserved, separate-evaluation recipe at both official budgets.

The imported repeated-lifting measurements describe the original experiment.

Fresh diagnostic trajectories cover the three-solver comparison, both official budget paths, and full second attempts on D_1 and B_3. [Standalone viewers, Windows opening commands and manifests](visualizations/README.md)

Run the focused mocked integration and regression checks from this worktree:

```bash
source experiments/polish/lbfgsb_polish/environment.sh
run_python -m unittest discover -s tests -p test_combined_lifting.py -v
run_python -m unittest discover -s tests -p test_repeated_lifting.py -v
run_python -m unittest discover -s tests -p test_short_lifting.py -v
run_python -m unittest discover -s tests -p test_lifting_integration.py -v
run_python -m unittest discover -s tests -p test_fused_edge_evaluation.py -v
```

If the virtual environment is in another checkout, substitute `taskset -c "${POLISH_CPU:-2}" /path/to/.venv/bin/python -B` for `run_python` after sourcing the environment from this worktree.

## Recipe interface regression

The combined solver supplies its terminal L-BFGS-B step explicitly to the original GNC recipe. The default recipe still uses BB-PGD. Recipe construction failures retain the projected course start and expose the error in `budget.recipe_error` and `experiments.pipelines.inspect_run`.

The combined tests above exercise the real recipe with a renamed BB-PGD label and verify diagnostics for a failed build. Run the mocked L-BFGS-B finalization check to verify that it still publishes its cached score without redundant pipeline scoring:

```bash
run_python -m unittest discover -s tests -p test_lbfgsb.py -k pipeline_finalizes -v
```

## Upstream deadline regression

The parent budget retains only offers evaluated before their originating cutoff. Cached scores carry their completion time, so a later gradient or recorder cannot disqualify an on-time score. Weighted LM returns its last on-time iterate and GNC skips the final pass after expiry. GNC still provides diagnostic weights to direct callers that request them.

Hop-count MDS and harmonic/spread initialization check deadlines between expensive calls. If short-budget initialization misses the upstream cutoff before an incumbent is scored, any escape starts from the projected course start and uses only the time left on the original clock. Native numerical-library calls can still overrun a deadline before returning control.

Two-hop sampling and weighted-LM assembly also check the clock between operations. At an exhausted handoff, the short-lifting benchmark and standalone continuation trials inherit the validated planar incumbent. New candidate scores still need to complete strictly before their cutoff.

Run the controlled-clock tests without running the official benchmarks:

```bash
run_python -m unittest discover -s tests -p test_pipeline_deadlines.py -v
run_python -m unittest discover -s tests -p test_short_lifting.py -k zero_escape_window -v
run_python -m unittest discover -s tests -p test_lifting_continuation.py -k exhausted_recovery -v
```
