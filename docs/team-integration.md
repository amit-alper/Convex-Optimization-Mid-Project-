# Team integration phase 1

`feature/team-integration` brings together the reviewed localization solver at `9e97beb` and the graph and refinement research at `4ace00b`, which includes `refine/fit-gnc-pipeline` at `698090f`. The course entry point for the reviewed solver is `solvers/gnc_v5_lbfgsb_combined_lifting.py`. The teammate controls can be run separately as `mds_lm.py`, `trusted_mds_lm.py`, and `trust_recycle.py`.

- The README and initialization package docstring had merge conflicts. Both now list the reviewed GNC and lifting route and the standalone research tools. Both package indexes contain documentation only.
- `optimizers/weighted_lm.py` serves the reviewed GNC recipe. The teammate controls import `optimizers/edge_weighted_lm.py` and `core/weighted.py`, which retain their separate APIs and damping schedule. `tests/test_steps.py` and `tests/test_trust.py` still use `BudgetLite` to exercise their original timing and scoring behavior. Future GNC recipe trials should use the reviewed `Budget`, whose offers must finish scoring before their cutoff.
- `experiments/common.py` supports the four numbered experiments and their saved tables and figures. The existing course benchmark and lifting experiment commands run through their original entry points. Git tracks `results/NN-name/` archives and ignores loose outputs and other directories under `results/`.
- The reviewed solver implementation, deadline safeguards, trajectory viewer code, and benchmark archive have the same file contents as `9e97beb`. Trust, new initializers, and the refinement steps are available through the research controls.

## Reproduce the checks

Phase 1 passed 206 Python tests, all 14 viewer tests including the published bundle, and all seven course smoke cases. Both report commands ran on B_1, all four numbered studies redrew from their saved outputs, and the 86 benchmark archive checksums matched.

Run from the repository root with the pinned Python dependencies and Node.js 22 available. The two course smoke commands use the supplied runner through `pipelines.benchmark`. Every smoke row should have status `ok` and a finite objective.

```bash
set -euo pipefail
repo=$(pwd)
scratch=$(mktemp -d)
python="$repo/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$scratch/matplotlib" PYTHONDONTWRITEBYTECODE=1

"$python" -B -m unittest discover -s tests -v
"$python" -B -m pipelines.benchmark solvers/gnc_v5_lbfgsb_combined_lifting.py \
    --only A_1.npz B_1.npz --run both --output "$scratch/combined-smoke.csv"
"$python" -B -m pipelines.benchmark solvers/mds_lm.py solvers/trusted_mds_lm.py solvers/trust_recycle.py \
    --only B_1.npz --run short --output "$scratch/controls-smoke.csv"

"$python" -B -m pipelines.graph_report --only B_1.npz > "$scratch/graph-report.md"
"$python" -B -m pipelines.outlier_report --only B_1.npz > "$scratch/outlier-report.md"
mkdir "$scratch/plot-replay"
cp -a course_package experiments pipelines results solvers "$scratch/plot-replay/"
(
    cd "$scratch/plot-replay"
    for experiment in experiments/0*/run.py; do
        "$python" -B "$experiment" --plot-only
    done
    "$python" -B experiments/flowcharts.py
)

(cd docs/benchmarks/final-4944b15 && sha256sum --check SHA256SUMS)
node tests/test_trajectory_viewer.js
```

For the 12 additional offline playback tests, download and verify the published ZIP using the [viewer guide](viewers/README.md), unzip it, and set `TRAJECTORY_VIEWERS_DIR` to the directory with the HTML files when running the same Node command.

The controlled-work check runs the real solver in separate processes with the same seed and a clock that advances by a fixed increment at every solver clock read. It covers squared loss at both budgets, short lifting on B_1, the long route on B_1 and D_1, and the single-lift control on B_1. All six snapshots matched exactly, including the final coordinate digests, official objectives, tagged offers, and lifting diagnostics. The long cases reached the repeat decision with insufficient time for a second lift. The combined-lifting unit tests exercise executing and validating that second attempt on a controlled clock.

```bash
mkdir "$scratch/reviewed"
git archive 9e97beb course_package solvers | tar -x -C "$scratch/reviewed"
"$python" -B experiments/team_integration/check_equivalence.py "$scratch/reviewed" > "$scratch/reviewed.jsonl"
"$python" -B experiments/team_integration/check_equivalence.py "$repo" > "$scratch/integrated.jsonl"
cmp "$scratch/reviewed.jsonl" "$scratch/integrated.jsonl"
```

## Proposed algorithm experiment

The initialization-only pilot found four reproducible regressions. It is archived, with the experimental initializer available as an explicit opt-in. [Pilot report and raw results](benchmarks/trust-initializer-5a6102d/REPORT.md)

The current continuation experiment uses the graph prior during both warm-up and GNC, with a log-scale fade based on the actual continuation parameter. [Three-arm plan and stage diagnostics](../experiments/team_integration/TRUST_EARLY.md)

1. After approval, add a separate experimental course entry point using the `wrap_recipe` hook in `gnc_v5_lbfgsb.run`. The short and repeated entry paths currently lack a pass-through for this hook. Reuse their existing finish functions, reserve, and polisher settings. Check that a wrapper which returns the original recipe reproduces the combined solver under the controlled clock at both budgets.
2. Change only the Huber initializer in the first trial. For collinear anchors, pass the teammate `keep_mask` to the existing hop-count MDS, with a fallback to the original start if masking disconnects free sensors from anchors. For the other Huber instances, pass graph-only `edge_trust` to `harmonic_start`, then run the original spread step. Compute scores within the existing upstream budget and keep the squared-loss route as the control for activation. Keep the original warm-up, GNC, polish, and lifting settings in this comparison.
3. Run the initializer trial against the combined solver on A_1, B_1, C_1, and D_1 at 5 and 20 seconds. Use matched seeds, one pinned CPU, the supplied runner, and reversed arm order for results that determine whether to proceed. Compare paired official objectives with the course's 0.01% tie tolerance. Record validity, runtime, and the score at the handoff to lifting. Require on-time feasible results, a reproducible gain, and no reproducible loss before expanding the trial to all 12 public instances.
4. If the first trial warrants further work, assess the teammate's trusted MDS candidate via `best_of_starts` in its own comparison and charge every candidate to the same upstream budget. Assess `trusted_warmup` and the early-round `fading_local` prior one at a time with a matched initializer. Keep pruning and recycling as standalone controls and use post-GNC residual scores and node strain for diagnostics.
