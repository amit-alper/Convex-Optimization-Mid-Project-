# Combined lifting solver

Use `solvers/gnc_v5_lbfgsb_combined_lifting.py` with the course solver interface. The entry point delegates directly to the reviewed optimization stages.

- At 5 seconds, it delegates to the short-lifting solver from `7b1266e`. That solver reserves 1.5 seconds for its single planar Huber escape and uses fused evaluation for upstream and zero-height polishing.
- At the reviewed long budget, the first Huber escape uses the existing 10-second cap and allocation. The optional repeat from `eec46b8` starts only after a strictly better first result and with at least 2 seconds left on the same clock. It recomputes curvature and uses the same recovery and validation routines. The long route keeps its original separate objective and gradient evaluation. Use `solve(param, max_time, repeat_lift=False)` for the single-lift control.
- Squared-loss inputs use the unreserved, separate-evaluation recipe at both official budgets.

The imported repeated-lifting measurements describe the original experiment. Timing and objective measurements for this combined entry point are pending.

Run the focused mocked integration and regression checks from this worktree:

```bash
source experiments/lbfgsb_polish/environment.sh
run_python -m unittest discover -s tests -p test_combined_lifting.py -v
run_python -m unittest discover -s tests -p test_repeated_lifting.py -v
run_python -m unittest discover -s tests -p test_short_lifting.py -v
run_python -m unittest discover -s tests -p test_lifting_integration.py -v
run_python -m unittest discover -s tests -p test_fused_edge_evaluation.py -v
```

If the virtual environment is in another checkout, substitute `taskset -c "${POLISH_CPU:-2}" /path/to/.venv/bin/python -B` for `run_python` after sourcing the environment from this worktree.

## Recipe interface regression

The combined solver supplies its terminal L-BFGS-B step explicitly to the original GNC recipe. The default recipe still uses BB-PGD. Recipe construction failures retain the projected course start and expose the error in `budget.recipe_error` and `pipelines.inspect_run`.

The combined tests above exercise the real recipe with a renamed BB-PGD label and verify diagnostics for a failed build. Run the mocked L-BFGS-B finalization check to verify that it still publishes its cached score without redundant pipeline scoring:

```bash
run_python -m unittest discover -s tests -p test_lbfgsb.py -k pipeline_finalizes -v
```
