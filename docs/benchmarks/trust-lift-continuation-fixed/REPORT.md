# Fixed-work trust and height continuation

The trust checkpoint improved the final planar objective on B_1 by 0.190% versus the matched restart control. C_1 and D_1 regressed by 0.293% and 0.379%. All six trials improved their common planar incumbent, returned with zero constraint violation, and matched their saved full-graph course scores on rescoring. [Final trial data](trials.csv) · [Saved inputs and positions](positions/)

## Final planar objectives

Objectives use units of 10⁻⁶. Parentheses give the percentage gain from the shared planar incumbent. The rightmost column compares treatment to control, with positive values favoring treatment.

| Instance | Incumbent | Restart control | Trust then unweighted | Paired gain |
| --- | ---: | ---: | ---: | ---: |
| B_1 | 3.728933 | 3.683288 (1.2241%) | 3.676277 (1.4121%) | +0.190% |
| C_1 | 12.795672 | 12.626890 (1.3191%) | 12.663842 (1.0303%) | −0.293% |
| D_1 | 43.124506 | 42.740859 (0.8896%) | 42.902697 (0.5143%) | −0.379% |

## Unweighted objectives through the stages

The recorded seed scores matched the archived unweighted seeds. The weighted checkpoint ended with a higher course objective than the control on all three instances. Restoring the full objective reversed that ordering on B_1 and C_1. On C_1, the treatment led through `h/2` and fell behind at `h/8`. On D_1 the gap narrowed after restoration and persisted through planar recovery. [Input checks](inputs.csv) · [Complete stage records](reports.jsonl)

| Instance | Arm | Checkpoint | Restored 3D | h/2 | h/8 | Zero height |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B_1 | Control | 3.241154 | 3.235144 | 3.240966 | 3.323526 | 3.683288 |
| B_1 | Treatment | 3.352800 | 3.232284 | 3.230000 | 3.314021 | 3.676277 |
| C_1 | Control | 11.278337 | 11.260247 | 11.260988 | 11.639396 | 12.626890 |
| C_1 | Treatment | 11.728594 | 11.228026 | 11.223615 | 11.655954 | 12.663842 |
| D_1 | Control | 38.226908 | 38.090113 | 38.135343 | 40.654875 | 42.740859 |
| D_1 | Treatment | 40.186159 | 38.160485 | 38.174535 | 40.862967 | 42.902697 |

The checkpoint and restored columns below show the peak absolute height in each arm. Both arms finished each positive recovery stage at its shared archived bound and reached zero height in the final stage. [Stage data](stages.csv)

| Instance | Seed peak | Checkpoint control / treatment | Restored control / treatment | Shared h/2 | Shared h/8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B_1 | 0.002768 | 0.026272 / 0.034655 | 0.048869 / 0.048960 | 0.025121 | 0.006280 |
| C_1 | 0.005221 | 0.049181 / 0.047180 | 0.072824 / 0.056617 | 0.036579 | 0.009145 |
| D_1 | 0.008668 | 0.079971 / 0.062994 | 0.074808 / 0.072022 | 0.040207 | 0.010052 |

## Evaluation counts and overhead

Counts are actual value-and-gradient evaluations. The arms share each stage cap. Differences in realized work come from earlier native convergence in the control. The transition score and the final planar validation are separate objective calls.

| Instance | Arm | Checkpoint | Restored 3D | h/2 | h/8 | Zero height |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B_1 | Control | 959 | 3,840 | 490 | 486 | 677 |
| B_1 | Treatment | 959 | 3,840 | 490 | 486 | 874 |
| C_1 | Control | 300 | 1,167 | 578 | 734 | 518 |
| C_1 | Treatment | 300 | 1,203 | 627 | 734 | 518 |
| D_1 | Control | 156 | 627 | 467 | 494 | 349 |
| D_1 | Treatment | 156 | 627 | 553 | 551 | 349 |

Graph trust took 16–27 ms of thread CPU time per treatment. The treatment used 197, 85, and 143 additional optimizer evaluations on B_1, C_1, and D_1 respectively. Total CPU differences include that additional work. The B_1 treatment’s recorded fixed-work wall time was 10.180 seconds. [Raw costs](trials.csv) · [Environment](environment.txt)

| Instance | Graph trust CPU (ms) | Checkpoint CPU control / treatment (s) | Total CPU control / treatment (s) |
| --- | ---: | ---: | ---: |
| B_1 | 18.6 | 1.555 / 1.507 | 10.466 / 10.909 |
| C_1 | 27.0 | 0.722 / 0.717 | 8.284 / 8.506 |
| D_1 | 16.1 | 0.247 / 0.245 | 3.362 / 3.623 |

All three pairs ran sequentially on logical CPU 2 with one numerical-library thread. All 228 Python tests passed, including weighted finite differences, coincidence handling, the two objective phases, hard evaluation caps, and late-score rejection. The input and result files also passed independent rescoring and bounds checks. [Experiment protocol and reproduction](../../../experiments/trust_lift_continuation/README.md)

The equal-time schedule includes two order-balanced repetitions per instance at the 10-second escape window. Its timed trials are deferred. [Equal-time schedule](timed-plan.csv)
