# Final public benchmark

The frozen combined solver at `4944b15` ran alongside four controls on all 12 public instances at 5 and 20 seconds. The course runner executed each solver in a fresh child process with seed 0 and no stage or trajectory probes. **120/120 primary calls produced valid official scores.** Runs were sequential on one pinned logical CPU, with one math-library thread and rotating arm order.

[Per-instance objectives, runtime and peak RSS](per-instance.csv) · [Primary raw CSV](official.csv) · [Manifest](manifest.json) · [Verified imports](preflight/imports-gnc_v5.json)

## Objective results

Positive relative improvement means a lower loss for the final solver. For each valid pair the value is 100 × (control objective − final objective) / control objective. The summary uses the median across cases with two valid scores. Wins, ties and losses apply the course’s 0.01% relative tolerance. Primary counts exclude follow-ups.

| Control | 5 s W / T / L | 5 s median gain | 20 s W / T / L | 20 s median gain |
|:--|--:|--:|--:|--:|
| MDS-MAP + PGD | 9 / 3 / 0 | +5.221% | 9 / 3 / 0 | +4.648% |
| LM from x0 | 12 / 0 / 0 | +21.897% | 12 / 0 / 0 | +15.020% |
| Original GNC-v5 | 9 / 3 / 0 | +0.757% | 9 / 3 / 0 | +0.907% |
| GNC + L-BFGS-B | 9 / 3 / 0 | +0.700% | 9 / 3 / 0 | +0.907% |

### By instance family

The table compares the final solver with the same-revision L-BFGS-B-only control. The family CSV covers all pairs and includes the number of valid comparisons, median and range.

| Family | 5 s W / T / L | 5 s median gain | 20 s W / T / L | 20 s median gain |
|:--|--:|--:|--:|--:|
| A | 0 / 3 / 0 | +0.000% | 0 / 3 / 0 | +0.000% |
| B | 3 / 0 / 0 | +3.006% | 3 / 0 / 0 | +3.163% |
| C | 3 / 0 / 0 | +0.604% | 3 / 0 / 0 | +0.953% |
| D | 3 / 0 / 0 | +0.717% | 3 / 0 / 0 | +0.860% |

[All pairwise results by budget](pairwise-by-budget.csv) · [All pairwise results by family](pairwise-by-family.csv) · [Per-instance comparison data](pairwise-primary.csv)

## Runtime and memory

Median wall time and sampled peak resident memory are calculated over valid primary runs. The course runner times the solver call and grades the projected return.

| Solver | 5 s median wall | 5 s median MiB | 20 s median wall | 20 s median MiB |
|:--|--:|--:|--:|--:|
| MDS-MAP + PGD | 4.304 s | 76.6 | 17.130 s | 79.5 |
| LM from x0 | 4.364 s | 77.0 | 17.863 s | 78.4 |
| Original GNC-v5 | 4.252 s | 78.5 | 17.003 s | 78.0 |
| GNC + L-BFGS-B | 3.881 s | 94.6 | 5.537 s | 94.7 |
| Final combined | 4.223 s | 93.9 | 15.665 s | 93.7 |

The final solver’s longest valid primary calls were 4.227 s at 5 s and 16.980 s at 20 s. The earlier hardening audit supplies raw feasibility, internal-deadline, and stage-execution checks.

[Resource summaries by budget](resources-by-budget.csv) · [Resource summaries by family](resources-by-family.csv) · [Earlier hardening audit](references/hardening-stage-summary.txt)

## Targeted follow-ups

The final solver had no primary losses under the course tolerance. No near-tie required a repeat for a presentation claim. The suite ends with the primary matrix.

## What the component experiments established

- **Original control and polishing.** The archived team baseline runs provide historical context. The matched L-BFGS-B experiment reused the planar handoff and equal polishing windows. [Course baseline history](references/course-baselines.md) · [Polishing](references/lbfgsb-polish.md)
- **Lift and recovery.** Negative curvature and descent in 3D established a viable escape. Abrupt and gradual recovery shared the same lift. Gradual recovery won all six recovery-only pairs and all three pairs that charged both arms for preparing the lift. The 5-second shared-incumbent study and the rotating allocation study support the short escape policy. [Dimension lifting](references/dimension-lifting.md) · [Continuation](references/height-continuation.md) · [Short lift](references/short-lifting-fused.md) · [Allocation](references/short-allocation.md)
- **Repeat and compute.** The shared first-lift experiment found material second-attempt gains in 20 of 27 Huber pairs. The audited release ran six second attempts in its primary pass, including five improvements. Fixed-work fusion established identical evaluations and lower per-evaluation CPU time. The release uses fused planar evaluation for the 5-second Huber route and separate evaluation at 20 seconds. [Repeat lifting](references/repeated-lifting.md) · [Fused evaluation](references/fused-edge.md)

The fresh matrix compares complete timed pipelines. It uses a new incumbent per solve. The 5-second final-vs-L-BFGS-B contrast includes both the escape reservation and fusion. The 20-second contrast includes the first lift and the gated repeat. The archived matched experiments isolate work or share an incumbent to support component-level claims.

## Presentation files

- [Per-instance objective improvement](plots/objective-improvement.pdf) · [PNG](plots/objective-improvement.png)
- [Win/tie/loss outcomes](plots/course-outcomes.pdf) · [PNG](plots/course-outcomes.png)
- [Solver time and memory](plots/runtime-memory.pdf) · [PNG](plots/runtime-memory.png)

[Reproduce the run](run_benchmark.sh) · [Analysis script](analyze.py) · [Reference provenance](references/INDEX.md)
