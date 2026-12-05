# Sequential height recovery from archived 4D layouts

Sequential 4D → 3D → 2D recovery lowered the final official planar objective relative to simultaneous 4D → 2D recovery on B_1 and C_1. On D_1 it raised the score slightly. The reference that started from the archived bounded 3D solution finished best on all three instances.

## Official planar results

Scores are multiplied by **1,000,000**. Lower is better. Percentage differences are relative to the indicated comparison arm. Each retained score improved the original planar incumbent and matched an independent course-objective evaluation of the saved coordinates.

| Instance | Original planar | Simultaneous 4D | Sequential 4D | 3D reference | Seq. vs sim. | Seq. vs ref. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B_1 | 3.728933 | 3.703259 | 3.671863 | 3.642172 | -0.848% | +0.815% |
| C_1 | 12.795672 | 12.777969 | 12.680429 | 12.620674 | -0.763% | +0.473% |
| D_1 | 43.124506 | 42.818825 | 42.862723 | 42.728319 | +0.103% | +0.315% |

## Where the difference arose

The two 4D arms used the identical bounded array for each instance. Rotating the two height columns about the fixed anchor plane preserved the course objective exactly at the recorded precision. The rotation was checked inside the treatment's clock, before reducing any height.

| Instance | Before SVD (×10⁶) | After SVD (×10⁶) | Absolute difference |
| --- | ---: | ---: | ---: |
| B_1 | 3.077695622 | 3.077695622 | 0 |
| C_1 | 10.740380644 | 10.740380644 | 0 |
| D_1 | 36.505127265 | 36.505127265 | 0 |

Just before the final drop, the sequential arm had a higher lifted score than the simultaneous arm on every instance. Once all heights were removed, that ordering reversed. On B_1 the unpolished planar score fell from 4.679213 with simultaneous recovery to 4.161621 with sequential recovery. The corresponding values were 15.007922 to 13.752265 on C_1 and 45.056291 to 43.898285 on D_1, all in the table's units. D_1 lost that advantage during planar polishing, so a better projection alone was insufficient to predict the final score.

The archived stage tables give the score immediately before each bound change or coordinate removal, immediately after it, and after optimization. They include the exact 4D → 3D and final planar drops, the intervening weak-axis and strong-axis reductions, and their individual runtimes and evaluation counts. [Stage tables](STAGES.md) · [Full-precision log](trials.jsonl)

## Runtime, work and feasibility

All nine calls ran sequentially on logical CPU 2 with a single numerical-library thread. Each received a 5.000-second recovery-only allowance including SVD where applicable, with a 3.000-second allocation for planar L-BFGS-B. All nine completed every scheduled stage, passed the timed official validation, had zero raw constraint violation and returned within 5 seconds. The longest took 4.958 seconds.

| Trial | Wall s | Planar polish s | Lifted fused calls | Polish scores | Polish gradients | All separate scores |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B_1 simultaneous | 4.958 | 2.991 | 1077 | 1408 | 1408 | 1413 |
| B_1 sequential | 3.618 | 1.652 | 1215 | 779 | 779 | 788 |
| B_1 reference | 3.889 | 1.923 | 1321 | 921 | 921 | 926 |
| C_1 sequential | 3.786 | 1.819 | 768 | 587 | 587 | 596 |
| C_1 reference | 4.180 | 2.213 | 858 | 698 | 698 | 703 |
| C_1 simultaneous | 4.059 | 2.092 | 741 | 656 | 656 | 661 |
| D_1 reference | 2.301 | 0.706 | 1104 | 349 | 349 | 354 |
| D_1 simultaneous | 2.652 | 0.824 | 1137 | 416 | 416 | 421 |
| D_1 sequential | 2.795 | 0.829 | 1272 | 403 | 403 | 412 |

All separate scores include the planar polish scores. Lifted fused calls count both an objective and its gradient and are reported separately. On B_1, sequential recovery returned a better final solution than simultaneous recovery with 779 versus 1,408 planar score evaluations. Equal allocation allowed either optimizer to finish early.

## Interpretation and limitations

Removing the weaker height first produced a more favorable immediate planar projection for these three saved 4D solutions. The final advantage over simultaneous recovery held in two cases. The 3D reference started from a different bounded geometry, so its three wins compare the archived paths and do not isolate the recovery schedule.

There was one recorded run per arm per instance, one archived starting point per dimension, and no measurement of run-to-run variability. Execution positions rotate across instances. The sequential arm fits five lifted stages and their L-BFGS-B restarts into the time the control devotes to two stages. Its smaller per-stage allowances, extra restarts and the order of dimension removal can all influence the outcome. The SVD selects the weaker axis by geometric energy. That criterion does not measure an axis's contribution to planar objective quality. The trial compares recovery only and gives no end-to-end course-budget estimate.

The harness and preset schedule were committed at `659c9f5`, on top of the original pilot at `4fb5bc3`. The full suite passed 230 tests. Archived stage seeds and optimized endpoints can be independently rescored using the verify command. To check the raw file hashes from this directory, run `sha256sum -c SHA256SUMS`. [Protocol and reproduction](../../../experiments/dimension_lifting_4d/SEQUENTIAL_RECOVERY.md) · [Environment and source checksums](environment.json) · [Previous lifting pilot](../dimension-lifting-4d/REPORT.md)
