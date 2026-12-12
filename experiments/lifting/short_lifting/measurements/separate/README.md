# Shared-incumbent 5-second benchmark

The pilot ran B_1, C_1 and D_1 in forward and reversed arm order. The extension repeated the same procedure on the other six public Huber instances. Every group had a fresh shortened upstream run and arms 2–4 shared its coordinates and cap. Objective comparisons use the course's 0.01% relative tie tolerance. Seed 0 and one math-library thread were used throughout on logical CPU 2.

The reference used the normal 4.25 s allocation and fused entry point from `33d13e4`. The shortened upstream, ordinary escape and short lifting used the separate evaluator in the prepared `8465856` harness. The convexification adapter and its fused observer-enabled optimizer resolved to the original checkout at `8041449`. The upstream quality change is therefore relative to the reviewed reference and includes both allocation and evaluator differences. The official convexification entry point uses its own fused upstream, so its official-runner scores are a live check with fresh starts.

## Matched win / tie / loss

| Comparison | Pilot (6) | Extension (12) | All (18) |
|---|---:|---:|---:|
| Ordinary vs Reviewed | 3/3/0 | 2/8/2 | 5/11/2 |
| Convexification vs Reviewed | 5/1/0 | 8/4/0 | 13/5/0 |
| Short lifting vs Reviewed | 6/0/0 | 12/0/0 | 18/0/0 |
| Convexification vs Ordinary | 4/2/0 | 8/4/0 | 12/6/0 |
| Short lifting vs Ordinary | 6/0/0 | 12/0/0 | 18/0/0 |
| Short lifting vs Convexification | 6/0/0 | 12/0/0 | 18/0/0 |

## Matched objectives and upstream cost

A positive upstream cost is worse than the reviewed objective. A positive escape gain is an objective reduction relative to the common incumbent.

| Instance | Order | Reviewed | Shared upstream | Upstream cost | Ordinary | Convexification | Short lifting | Convex gain | Lift gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B_1 | forward | 3.732118339e-06 | 3.732157554e-06 | +0.0011% | 3.732118322e-06 | 3.672955885e-06 | 3.617406656e-06 | 1.5863% | 3.0747% |
| C_1 | forward | 1.279481916e-05 | 1.278499629e-05 | -0.0768% | 1.278399516e-05 | 1.276239132e-05 | 1.268366754e-05 | 0.1768% | 0.7926% |
| D_1 | forward | 4.312450613e-05 | 4.311583348e-05 | -0.0201% | 4.311583348e-05 | 4.311583348e-05 | 4.279856119e-05 | 0.0000% | 0.7359% |
| B_1 | reversed | 3.732118347e-06 | 3.732133981e-06 | +0.0004% | 3.732133981e-06 | 3.672998183e-06 | 3.63070963e-06 | 1.5845% | 2.7176% |
| C_1 | reversed | 1.279521022e-05 | 1.278456479e-05 | -0.0832% | 1.278384065e-05 | 1.276003892e-05 | 1.269284358e-05 | 0.1918% | 0.7174% |
| D_1 | reversed | 4.312450608e-05 | 4.31247103e-05 | +0.0005% | 4.31247103e-05 | 4.31247103e-05 | 4.267202663e-05 | 0.0000% | 1.0497% |
| B_2 | forward | 3.987888491e-06 | 3.987781341e-06 | -0.0027% | 3.987781341e-06 | 3.892390977e-06 | 3.8538638e-06 | 2.3921% | 3.3582% |
| B_3 | forward | 3.331813985e-06 | 3.331835951e-06 | +0.0007% | 3.33182454e-06 | 3.269544538e-06 | 3.229281406e-06 | 1.8696% | 3.0780% |
| C_2 | forward | 1.432751009e-05 | 1.432521758e-05 | -0.0160% | 1.432461792e-05 | 1.429304877e-05 | 1.421269107e-05 | 0.2246% | 0.7855% |
| C_3 | forward | 1.41203146e-05 | 1.414971823e-05 | +0.2082% | 1.41431782e-05 | 1.405018592e-05 | 1.400719641e-05 | 0.7034% | 1.0072% |
| D_2 | forward | 3.693942167e-05 | 3.693942185e-05 | +0.0000% | 3.693942185e-05 | 3.693942185e-05 | 3.666318917e-05 | 0.0000% | 0.7478% |
| D_3 | forward | 3.277317282e-05 | 3.277318601e-05 | +0.0000% | 3.277318601e-05 | 3.277318601e-05 | 3.252999055e-05 | 0.0000% | 0.7421% |
| B_2 | reversed | 3.987779942e-06 | 3.987781516e-06 | +0.0000% | 3.987781516e-06 | 3.892390993e-06 | 3.865012966e-06 | 2.3921% | 3.0786% |
| B_3 | reversed | 3.331813985e-06 | 3.331831013e-06 | +0.0005% | 3.331831013e-06 | 3.265370749e-06 | 3.215785728e-06 | 1.9947% | 3.4829% |
| C_2 | reversed | 1.432751012e-05 | 1.432495133e-05 | -0.0179% | 1.432452822e-05 | 1.429174389e-05 | 1.422510682e-05 | 0.2318% | 0.6970% |
| C_3 | reversed | 1.41203845e-05 | 1.414653515e-05 | +0.1852% | 1.413331246e-05 | 1.406962584e-05 | 1.402985888e-05 | 0.5437% | 0.8248% |
| D_2 | reversed | 3.693942158e-05 | 3.693942157e-05 | -0.0000% | 3.693942157e-05 | 3.693942157e-05 | 3.668898245e-05 | 0.0000% | 0.6780% |
| D_3 | reversed | 3.277317283e-05 | 3.277318094e-05 | +0.0000% | 3.277318094e-05 | 3.277318094e-05 | 3.262066921e-05 | 0.0000% | 0.4654% |

Each cell below is the median [min, max] percent. Positive gains favor the row method.

| Method | Gain vs shared incumbent | Gain vs reviewed | Gain vs matched ordinary |
|---|---:|---:|---:|
| Ordinary | 0.0000 [0.0000, 0.0935] | -0.0000 [-0.1619, 0.0889] | — |
| Convexification | 0.2282 [0.0000, 2.3921] | 0.2642 [-0.0005, 2.3947] | 0.2246 [-0.0000, 2.3921] |
| Short lifting | 0.8087 [0.4654, 3.4829] | 0.8012 [0.4653, 3.4824] | 0.7831 [0.4654, 3.4829] |

Shared incumbent vs reviewed was 5/11/2 W/T/L. The median [min, max] cost was 0.0000 [-0.0832, 0.2082]%. The largest cost was 0.2082% on C_3 (forward). The largest improvement was 0.0832% on C_1 (reversed).

## Timings and deadline compliance

Durations are median [min, max] seconds. Matched charged time adds the measured shared upstream and one escape call. Official times include the complete live entry point in the course runner.

| Arm | Matched upstream | Matched escape | Matched charged | Matched ≤4.25 s / ≤5 s | Matched feasible | Official time | Official ≤4.25 s / ≤5 s | Official feasible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reviewed | 3.5762 [3.2813, 4.2439] | — | 3.5762 [3.2813, 4.2439] | 18/18 | 18/18 | 3.5799 [3.3823, 4.2434] | 9/9 | 9/9 |
| Ordinary | 2.7414 [2.7212, 2.7448] | 0.0161 [0.0140, 1.4784] | 2.7590 [2.7367, 4.2189] | 18/18 | 18/18 | 2.7598 [2.7557, 4.2216] | 9/9 | 9/9 |
| Convexification | 2.7414 [2.7212, 2.7448] | 1.4349 [1.1188, 1.4697] | 4.1782 [3.8401, 4.2110] | 18/18 | 18/18 | 4.2060 [3.8323, 4.2123] | 9/9 | 9/9 |
| Short lifting | 2.7414 [2.7212, 2.7448] | 1.4782 [1.4748, 1.4805] | 4.2208 [4.2001, 4.2229] | 18/18 | 18/18 | 4.2223 [4.1749, 4.2250] | 9/9 | 9/9 |

The shared escape cap was 1.5000 [1.5000, 1.5000] s. 54/54 escapes finished within their matched cap.

| Arm | Stage | Observations | Stage time (s) |
|---|---|---:|---:|
| Reviewed | initialize | 18 | 0.5069 [0.0992, 0.8920] |
| Reviewed | warmup (squared) | 18 | 0.0658 [0.0537, 0.1678] |
| Reviewed | gnc | 18 | 1.0779 [0.8018, 1.6724] |
| Reviewed | polish lm | 18 | 1.3778 [0.7920, 1.5322] |
| Reviewed | polish lbfgsb | 18 | 0.7050 [0.4740, 1.0056] |
| shared-upstream | initialize | 18 | 0.5046 [0.0919, 0.8842] |
| shared-upstream | warmup (squared) | 18 | 0.0634 [0.0525, 0.1264] |
| shared-upstream | gnc | 18 | 1.0635 [0.7752, 1.2732] |
| shared-upstream | polish lm | 18 | 0.6171 [0.3476, 0.7954] |
| shared-upstream | polish lbfgsb | 18 | 0.6075 [0.3340, 0.7801] |
| Ordinary | ordinary | 18 | 0.0135 [0.0119, 1.4740] |
| Ordinary | setup | 18 | 0.0017 [0.0013, 0.0029] |
| Ordinary | validation | 18 | 0.0009 [0.0008, 0.0023] |
| Convexification | alpha=0.25 | 18 | 0.2147 [0.2108, 0.2171] |
| Convexification | alpha=0.5 | 18 | 0.2165 [0.2135, 0.2175] |
| Convexification | alpha=1 | 18 | 1.0007 [0.6839, 1.0329] |
| Convexification | setup | 18 | 0.0018 [0.0014, 0.0031] |
| Convexification | validation | 18 | 0.0010 [0.0008, 0.0040] |
| Short lifting | setup | 18 | 0.0017 [0.0013, 0.0029] |
| Short lifting | curvature | 18 | 0.0321 [0.0282, 0.0542] |
| Short lifting | lift | 18 | 0.6466 [0.6356, 0.6485] |
| Short lifting | validation | 18 | 0.0009 [0.0008, 0.0015] |
| Short lifting | h/2 | 18 | 0.1545 [0.1505, 0.1567] |
| Short lifting | h/8 | 18 | 0.1608 [0.1569, 0.1634] |
| Short lifting | zero | 18 | 0.4799 [0.4707, 0.4834] |

## Official runner objectives

The shortened ordinary live check used a thin wrapper around the same upstream and ordinary finishing step. The other three ran their checked-in `solver(param, max_time)` entry points.

| Instance | Reviewed | Ordinary | Convexification | Short lifting |
|---|---:|---:|---:|---:|
| B_1 | 3.732118289e-06 | 3.732118296e-06 | 3.672677274e-06 | 3.637905112e-06 |
| C_1 | 1.278829255e-05 | 1.27833926e-05 | 1.274774834e-05 | 1.265851054e-05 |
| D_1 | 4.312450609e-05 | 4.312450963e-05 | 4.31245061e-05 | 4.276548283e-05 |
| B_2 | 3.987779937e-06 | 3.98778116e-06 | 3.89239078e-06 | 3.852506711e-06 |
| B_3 | 3.331813985e-06 | 3.331833058e-06 | 3.268107613e-06 | 3.234572006e-06 |
| C_2 | 1.432751012e-05 | 1.431932799e-05 | 1.429040342e-05 | 1.426860775e-05 |
| C_3 | 1.412042158e-05 | 1.41417569e-05 | 1.407895105e-05 | 1.406155653e-05 |
| D_2 | 3.693942157e-05 | 3.69394217e-05 | 3.693942155e-05 | 3.66552312e-05 |
| D_3 | 3.277317288e-05 | 3.277317783e-05 | 3.277317432e-05 | 3.25113003e-05 |

| Live comparison | W/T/L |
|---|---:|
| Ordinary vs Reviewed | 2/6/1 |
| Convexification vs Reviewed | 6/3/0 |
| Short lifting vs Reviewed | 9/0/0 |
| Convexification vs Ordinary | 6/3/0 |
| Short lifting vs Ordinary | 9/0/0 |
| Short lifting vs Convexification | 9/0/0 |

## Verification

The full short-lifting suite passed all 98 tests. The full convexification suite passed all 99 tests from a writable archive of `8041449`. The adapter, delegated escape and optimizer were byte-checked against that commit in the original checkout before timing. All 18 matched coordinate archives were independently rescored and checked for shared starts, matching caps, arm order and exact feasibility.

The run driver and matched coordinate archives are preserved locally under `results/short-lifting-8465856-vs-8041449/`. For a rerun, use a checkout of `8465856`, the original convexification checkout at `8041449`, and a fresh results directory with the driver. Set `REVIEWED_SOURCE` to a directory extracted with `git archive 33d13e4`, then run `bash one-thread.sh matched` followed by `bash one-thread.sh live`. [Matched trials](trials.csv) · [Stage timings](stages.csv) · [Official runner](official.csv) · [Provenance](provenance.json)
