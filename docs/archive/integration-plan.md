# Integrating the graph and outlier analysis into the GNC + lifting pipeline

This is the original teammate proposal. The [Phase 1 integration notes](team-integration.md) record the compatibility decisions and the staged experiment proposed after the repository merge.

Status: this branch (`refine/fit-gnc-pipeline`, from `refinemnt_and_graph_sturtcure`) is shaped to
fit that pipeline. **No merge yet.** The teammates' branches were only inspected, never changed.

## The reviewed localization pipeline at `9e97beb`

```
start (model, budget) -> x       rubber band + spread | hop-count MDS | MDS, picked by anchor_spread
steps [(name, (model, x, budget) -> x)]
    warmup   weighted_lm, rule w_squared()        wrong edges pull with no bound here
    gnc      gnc(..., local=weighted_lm)          Geman-McClure, mu from large to 1
    polish   weighted_lm, graded rule; then L-BFGS-B
finish       dimension lifting (5 s: a short lift; 20 s: repeated lifts)
Budget       deadline, share(f), expired(), offer(x, tag) keeps the best graded point
```

Protocols it uses:
- weight rule `r -> w` (`core/weights.py`)
- local solver `local(model, x, rule, budget, max_iters=, tag=)` (`gnc` takes `local=`)
- start `(model, budget) -> x`
- step `(model, x, budget) -> x`

Its `harmonic_start(edge_mask=, weights=)` and `hop_mds_start(edge_mask=)` accept a mask and
weights, and nothing passes them today.

Its gnc_v5 already beats our `trusted_mds_lm` at 20 s (C_1 1.263e-5 against 1.339e-5; the machines
differ). So our contribution is the **analysis as inputs** to that pipeline, not our solvers.

## What was changed here so that it fits

| Change | Why |
|---|---|
| `optimizers/weighted_lm.py` → `optimizers/edge_weighted_lm.py` | the only file both branches add, with different APIs |
| `run_weighted_lm(weight_rule=, max_iters=)`, `local_solver()` | the same weight-rule and `local` protocol as that pipeline's LM, so our steps run here and theirs drop in |
| `core/trust.py` | one entry point: `edge_scores`, `edge_trust`, `keep_mask`, `suspect_share`, `trusted_rule`, `fading_local` |
| `EdgeContext.at(x)` | re-scoring at new positions reuses the triangles |
| `outliers/residual_detectors.geman_mcclure_residual` | scores an edge exactly as GNC's final weight at mu = 1 discounts it |
| `refinement/steps.py` | `trusted_warmup`, and recycling/pruning as one `reweighted_cycles` step |
| `initialization/trusted_starts.py` | `trusted_mds_init`, `trust_inputs`, `best_of_starts` in the start protocol |
| `graph/agreement.node_strain` | fold strain usable inside a solver (experiment 03 now calls it) |
| `core/budget_lite.py` | stand-in for their `Budget`, for tests and entry files here; delete at merge |

`refinement/recycle.py`, `refinement/prune.py` and the entry solvers keep their deadline-based loops
unchanged, so experiments 02-03 still reproduce. Scoring every edge with the graph detectors takes
at most 15 ms (C_1, single thread).

## How each part helps, and why it doesn't break that pipeline

| Our part | Slot in their pipeline | Expected help | Why it can't break anything |
|---|---|---|---|
| `graph/structure`, `graph/triangles` | features beside `anchor_spread` | detects whether a graph has wrong edges, where it is weakly connected, and how long its trilateration chains are | pure functions of edges and distances, ≤ 15 ms |
| `edge_trust` | `harmonic_start(weights=trust)` | rubber-band springs skip false short edges; the analogue of our trusted-MDS gain | only the start changes; Budget still keeps the best point |
| `keep_mask` | `hop_mds_start(edge_mask=keep)` (collinear anchors, B) | hop counts that ignore suspect shortcuts | ≥ 3 edges kept per sensor |
| `trusted_mds_init` | a candidate in `best_of_starts` | won 17 of 18 B–D runs against baseline MDS | used only if its warmed-up score is the best offered |
| `best_of_starts` | replaces `choose_start` | guards against one bad start (C_1 at 5 s) | every candidate is offered; uses at most `BEST_OF_SHARE` of the time |
| `trusted_warmup` | replaces the squared warm-up | squared loss is where a wrong edge pulls hardest | 5 iterations; GNC and the polish are unchanged |
| `fading_local` | `gnc(local=fading_local(weighted_lm, trust, rounds))` | a trust prior in the early, almost-squared GNC rounds | the prior is gone after `rounds` calls; `gnc.py` is unchanged |
| `geman_mcclure_residual` | re-score after GNC | ranks restart or lift candidates by GNC's own notion of an outlier | diagnostic; never in the graded objective |
| `reweighted_cycles` | optional step | a few % at most (experiment 02); pruning that re-scores is unstable | off by default, for ablations |
| `suspect_share` | gate: skip trust when ≈ 0 (A) | avoids the ~1% cost of weighting on A (experiment 04) | read-only |
| `node_strain` | future gate for when and where to lift | B and C errors are regional (experiment 03) | read-only |

**Dropped:** regional reflect/rotate repair. Their `docs/research/graph-patch-escape.md` found it
no better than random perturbations.

## Original merge-day checklist

1. The original baseline is archived at `archive/localization-solver-9e97beb`. For new experiments, follow the [shared development workflow](research/team-integration.md#start-independent-work).
2. Bring over these files and folders:
   `solvers/graph/`, `solvers/outliers/`, `solvers/core/trust.py`,
   `solvers/initialization/trusted_mds.py`, `solvers/initialization/trusted_starts.py`,
   `solvers/refinement/`, and `tests/test_graph.py`, `test_outliers.py`, `test_trust.py`,
   `test_steps.py`.
3. Do not bring `core/budget_lite.py`. In `tests/test_steps.py`, use their `core.budget.Budget`.
4. Add one entry solver. It passes a `wrap_recipe` to `gnc_v5_lbfgsb.run` that:
   - replaces the start with `best_of_starts`;
   - replaces the warm-up with `trusted_warmup(local=weighted_lm)`;
   - passes `local=fading_local(weighted_lm, trust, rounds)` to `gnc`.

   None of their files are edited.
5. Benchmark against `gnc_v5_lbfgsb_combined_lifting.py` at 5 s and 20 s on all 12 instances
   through the course runner. Keep each piece only if it wins.

## Reproduce the checks on this branch

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest discover -s tests
python -B -m unittest tests.test_trust tests.test_steps -v
```
