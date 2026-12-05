# 4D lifting from fixed planar incumbents

The 4D escape found a lower bounded lifted objective on B_1, C_1 and D_1, and each advantage persisted through the h/8 stage. Dropping the heights reversed the ordering on all three instances. After planar polishing, the 4D official scores were **2.071%, 1.038% and 0.187% higher** than their respective 3D controls. Both arms improved every starting incumbent.

## Objective through recovery

All objectives in this table are multiplied by **1,000,000**. Lower is better. “Drop” scores the planar projection before zero-height polishing. “Retained” is the feasible planar point returned after timed official validation. Gain is the reduction from the common saved incumbent.

| Arm | Incumbent | Seed | Bounded lift | h/2 | h/8 | Drop | Retained | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B_1 3D | 3.728933 | 3.728309 | 3.235959 | 3.234740 | 3.293491 | 4.190999 | 3.635521 | 2.505% |
| B_1 4D | 3.728933 | 3.728318 | 3.077696 | 3.079179 | 3.177569 | 4.704528 | 3.710818 | 0.486% |
| C_1 3D | 12.795672 | 12.794966 | 11.260221 | 11.260973 | 11.639046 | 13.916026 | 12.626842 | 1.319% |
| C_1 4D | 12.795672 | 12.793980 | 10.740381 | 10.740229 | 11.294230 | 15.036626 | 12.757905 | 0.295% |
| D_1 3D | 43.124506 | 43.119447 | 38.085942 | 38.118356 | 40.654394 | 43.999241 | 42.728319 | 0.919% |
| D_1 4D | 43.124506 | 43.116292 | 36.505127 | 36.530628 | 39.879398 | 45.029161 | 42.808071 | 0.734% |

## Mode availability and geometry

Three unweighted modes passed the reviewed curvature checks in every arm. The two selected 4D directions had absolute cosine below 8 × 10⁻¹⁶ in all three cases. Every joint seed descended at its first amplitude and matched the 3D control's Frobenius height norm to rounding precision. The second singular value of the bounded 4D height matrix remained positive in every case, so the optimized layouts used both height directions.

| Arm | Seed height norm | Seed radial peak | Bounded component peak (h) | Bounded radial peak | Bounded height singular values |
| --- | ---: | ---: | ---: | ---: | ---: |
| B_1 3D | 0.00386156 | 0.00276837 | 0.05306171 | 0.05306171 | 0.598369 |
| B_1 4D | 0.00386156 | 0.00204588 | 0.04292966 | 0.04728646 | 0.529503, 0.318611 |
| C_1 3D | 0.00717222 | 0.00522100 | 0.07315760 | 0.07315760 | 0.700481 |
| C_1 4D | 0.00717222 | 0.00435101 | 0.06284204 | 0.06284551 | 0.689010, 0.561871 |
| D_1 3D | 0.01177429 | 0.00866764 | 0.08041437 | 0.08041437 | 0.821655 |
| D_1 4D | 0.01177429 | 0.00612895 | 0.06882323 | 0.07279038 | 0.725828, 0.625392 |

Each extra coordinate has its own ±0.25 bound. A single vertex can therefore move up to 0.353553 radially in 4D and 0.25 in 3D. The largest radial displacement at the end of bounded optimization was below 0.081 in every arm. Recovery applies h/2 and h/8 to both coordinates simultaneously, using each arm's own measured component peak shown above.

## Runtime and work

Wall times are seconds, except for curvature and seeding in milliseconds. Seeding is the measured initial lift time less its bounded optimizer time and includes surrounding bookkeeping. Evaluations count fused value-and-gradient calls in the bounded, h/2 and h/8 stages, respectively. The reviewed zero-height polisher reports elapsed time only.

| Arm | Curvature ms | Seeding ms | Bounded s | h/2 s | h/8 s | Zero s | Wall s | Thread CPU s | Evaluations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B_1 3D | 32.4 | 1.2 | 6.460 | 0.692 | 0.698 | 2.090 | 9.978 | 10.579 | 4531 / 473 / 471 |
| B_1 4D | 30.3 | 2.0 | 6.448 | 0.694 | 0.701 | 2.101 | 9.979 | 10.574 | 3968 / 419 / 412 |
| C_1 3D | 50.8 | 1.6 | 3.413 | 1.295 | 1.306 | 2.287 | 8.359 | 8.895 | 1503 / 528 / 549 |
| C_1 4D | 49.1 | 3.2 | 6.446 | 0.692 | 0.696 | 2.088 | 9.979 | 10.528 | 2522 / 251 / 252 |
| D_1 3D | 31.6 | 1.1 | 1.121 | 0.807 | 0.760 | 0.695 | 3.418 | 3.637 | 783 / 553 / 551 |
| D_1 4D | 30.0 | 11.9 | 2.949 | 1.233 | 1.369 | 0.845 | 6.440 | 6.826 | 1858 / 772 / 887 |

Normalized by the number of bounded optimizer evaluations, 4D used 14.0%, 12.6% and 10.9% more wall time per evaluation on B_1, C_1 and D_1, respectively. This includes L-BFGS-B work between evaluations. B_1 exhausted the bounded stage window in both arms. On C_1 the 3D bounded optimizer converged early, which left longer h/2 and h/8 stages, while 4D exhausted its bounded stage window. Both D_1 arms converged in the bounded and positive-height recovery stages and returned well before the deadline. The D_1 result shows that a worse planar recovery also occurred when neither arm exhausted the escape allowance.

All six arms reached zero-height polish, returned within the 10-second wall deadline and had zero raw course constraint violation. The retained planar scores matched independent rescoring of the archived arrays. The calling-thread CPU clock on this WSL2 run reported more seconds than the monotonic wall clock. Deadline compliance uses the same monotonic wall clock as the solver. The process affinity was one logical CPU throughout.

## Scope and reproduction

One pair per instance measures these particular transitions. The strict lifted improvements and two nonzero height singular values show that the optimizer exploited the fourth coordinate. The three recovered planar outcomes provide no evidence of a better planar basin under this schedule. Different dimensions admit different geometries, have different costs per evaluation, and can leave different amounts of time for recovery. These six trials cannot establish that a particular basin is inaccessible in 3D.

The experiment used revision `9666098`, based on shared integration commit `5c7c86e`, on an Intel Core i7-13650HX with logical CPU 2 pinned. No parameter search or repeat trials were performed. The full repository suite passed 225 tests, including seven new numerical, deadline and recovery checks. [Implementation, seed rules and reproduction commands](../../../experiments/dimension_lifting_4d/README.md)

Full precision scores, stage times, stopping reasons and evaluation counts are in the [trial log](trials.jsonl). The [environment](environment.json) records versions, execution order, CPU affinity, numerical thread limits and input hashes. Each adjacent NPZ contains the verified seed, best bounded state and retained planar state. To check the raw archive from this directory, run `sha256sum -c SHA256SUMS`.
