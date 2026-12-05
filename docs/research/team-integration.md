# Team integration research

`main` contains the stable, reviewed release. `feature/team-integration` is the shared development base. The course entry point is [the reviewed combined solver](../../solvers/gnc_v5_lbfgsb_combined_lifting.py). The checkpoint includes the initialization pilot archive at `8d3c605`, where its initializer is opt-in. The combined solver, course package, and pinned dependencies have the same contents as at the reviewed `5a6102d` checkpoint.

## Experiment index

Each annotated tag identifies a permanent snapshot with the implementation, tests, and archived evidence. The reports describe the exact measured revisions, commands, and limits. Keep published tags at their original commits and use a new tag for corrections or follow-up experiments.

| Study | Tag | Archive commit | Report and replay instructions |
| --- | --- | --- | --- |
| Integration baseline | `research/team-merge` | `c24dd24` | [Merge scope, compatibility, and verification][merge] |
| Trust-aware initialization pilot | `research/trust-initializer-pilot` | `8d3c605` | [Official runs, reversed repeats, stage traces, and saved layouts][pilot] |
| Initializer follow-up | `research/trust-initializer-fixed-work` | `36e934f` | [Fixed-work and GNC ladder replays, overhead analysis, and best-of-starts feasibility][initializer-fixed] |
| Warmup controls under matched work | `research/warmup-matched-fixed-work` | `02be4ee` | [Three warmup arms, capped replay, execution plans, and early-trust snapshots][warmup-fixed] |
| Early trust and warmup development study | `research/early-trust-official-budgets` | `eb65390` | [Five-arm, 150-trial official-budget comparison and targeted diagnostics][early] |
| Held-out warmup generalization | `research/warmup-heldout-public-huber` | `5eae46d` | [Three warmup arms on six held-out instances at both budgets][heldout] |
| Late edge-trust continuation | `research/late-edge-trust-continuation` | `d791437` | [Matched planar escape, late trust, and dimension lifting comparison][late] |
| Trust-guided lifting | `research/trust-guided-lifting` | `c2b8f39` | [Fixed-work direction screen][guided-screen] · [Matched candidate-count lifting benchmark][guided] |
| Trust and height continuation | `research/trust-height-continuation-fixed-work` | `037a8d4` | [Six matched fixed-work trials and the prepared equal-time plan][height] |

The shared development base also carries the [numbered teammate studies](../../experiments/README.md), the [original integration plan](../integration-plan.md), and the [reviewed solver benchmark](../benchmarks/final-4944b15/REPORT.md).

## Reproduce a past experiment

Fetch the research tags and open a detached worktree for the study. This example keeps the held-out experiment and its outputs in a separate checkout.

```sh
git fetch origin 'refs/tags/research/*:refs/tags/research/*'
git worktree add --detach ../opt-warmup-heldout research/warmup-heldout-public-huber
cd ../opt-warmup-heldout
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
(cd docs/benchmarks/warmup-heldout-eb65390 && sha256sum -c SHA256SUMS)
```

Start with the saved CSV and JSON results and the report's analysis commands. Follow the report's CPU, dependency, and work-limit settings when rerunning a trial. Record the checkout commit, seed, protocol, elapsed time, and feasibility, and use a fresh output path for every run.

The 72 large warmup NPZ frame archives are backed up locally in Liam's `/home/liam0/opt-team-integration/results/team-research-backup/`. Their per-file and tar SHA-256 checksums, JSON frame metadata, and numerical results are in the warmup tag. Exact coordinate replay from the saved arrays requires the local tar files. [Geometry inventory and restore commands][warmup-geometry]

## Start independent work

Every teammate creates one branch per experiment, named `experiments/<experiment-name>`. Start from the latest remote integration commit. For example, choose an unused experiment name and run the following from an existing clone.

```sh
git fetch origin
git switch --no-track -c experiments/outlier-detector origin/feature/team-integration
git rev-parse HEAD
# Commit the experiment code, tests, and reproduction notes here.
git push -u origin experiments/outlier-detector
```

Record the starting commit and the control solver in the experiment report. Target `feature/team-integration` for the experiment PR. Ask a teammate to reproduce the checks and review the change before seeking merge approval. Promote reviewed releases to `main` through a separate PR. [Project workflow](../../AGENTS.md)

For historical replays, `research/team-integration-checkpoint` identifies the original shared checkpoint. Older copies of the integration proposal refer to the localization solver by its former branch name. Use the tag `archive/localization-solver-9e97beb` to check out that exact baseline. [Archived localization solver](https://github.com/amit-alper/Convex-Optimization-Mid-Project-/tree/9e97beb)

[merge]: https://github.com/amit-alper/Convex-Optimization-Mid-Project-/blob/c24dd24/docs/team-integration.md
[pilot]: ../benchmarks/trust-initializer-5a6102d/REPORT.md
[initializer-fixed]: https://github.com/amit-alper/Convex-Optimization-Mid-Project-/blob/36e934fa4c17e108d718ec636254fa718cb8cb13/docs/benchmarks/trust-initializer-investigation-8d3c605/REPORT.md
[warmup-fixed]: https://github.com/amit-alper/Convex-Optimization-Mid-Project-/blob/02be4ee5bc86810cd17dc31e18a4c263321fb44b/docs/benchmarks/warmup-fixed-work-f8232d3/REPORT.md
[early]: https://github.com/amit-alper/Convex-Optimization-Mid-Project-/blob/eb65390/docs/benchmarks/trust-early-f8232d3/REPORT.md
[heldout]: https://github.com/amit-alper/Convex-Optimization-Mid-Project-/blob/5eae46d/docs/benchmarks/warmup-heldout-eb65390/REPORT.md
[late]: https://github.com/amit-alper/Convex-Optimization-Mid-Project-/blob/d791437/docs/benchmarks/edge-trust-continuation-86fe094/REPORT.md
[guided-screen]: https://github.com/amit-alper/Convex-Optimization-Mid-Project-/blob/c2b8f39/experiments/trust_guided_lifting/README.md#fixed-work-screen
[guided]: https://github.com/amit-alper/Convex-Optimization-Mid-Project-/blob/c2b8f39/docs/benchmarks/trust-guided-lifting-8edaea8/REPORT.md
[height]: https://github.com/amit-alper/Convex-Optimization-Mid-Project-/blob/037a8d4/docs/benchmarks/trust-lift-continuation-fixed/REPORT.md
[warmup-geometry]: https://github.com/amit-alper/Convex-Optimization-Mid-Project-/blob/02be4ee5bc86810cd17dc31e18a4c263321fb44b/docs/benchmarks/warmup-fixed-work-f8232d3/REPORT.md#geometry-backups
