# Shared-incumbent 5-second benchmark with fused evaluation

The pilot ran B_1, C_1 and D_1 in forward and reversed arm order. The extension repeated the same procedure on the other six public Huber instances. Every group had a fresh shortened upstream run and arms 2–4 shared its coordinates and cap. Objective comparisons use the course's 0.01% relative tie tolerance. Seed 0 and one math-library thread were used throughout on logical CPU 2.

The reference used the normal 4.25 s allocation and fused entry point from `33d13e4`. The shortened upstream, ordinary escape and short-lifting planar recovery used the fused evaluator at `f343a4b`. The convexification adapter and its fused observer-enabled optimizer resolved to the original checkout at `8041449`. The 1.5 s cap, lifting parameters and both continuation schedules were unchanged. The official entry points generated fresh upstream starts.

## Matched win / tie / loss

| Comparison | Pilot (6) | Extension (12) | All (18) |
|---|---:|---:|---:|
| Ordinary vs Reviewed | 2/2/2 | 2/8/2 | 4/10/4 |
| Convexification vs Reviewed | 4/2/0 | 8/4/0 | 12/6/0 |
| Short lifting vs Reviewed | 6/0/0 | 12/0/0 | 18/0/0 |
| Convexification vs Ordinary | 4/2/0 | 8/4/0 | 12/6/0 |
| Short lifting vs Ordinary | 6/0/0 | 12/0/0 | 18/0/0 |
| Short lifting vs Convexification | 6/0/0 | 12/0/0 | 18/0/0 |

## Matched objectives and upstream cost

A positive upstream cost is worse than the reviewed objective. A positive escape gain is an objective reduction relative to the common incumbent.

| Instance | Order | Reviewed | Shared upstream | Upstream cost | Ordinary | Convexification | Short lifting | Convex gain | Lift gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B_1 | forward | 3.721708026e-06 | 3.732120256e-06 | +0.2798% | 3.732120256e-06 | 3.672676824e-06 | 3.628180426e-06 | 1.5928% | 2.7850% |
| C_1 | forward | 1.279440674e-05 | 1.278784133e-05 | -0.0513% | 1.278403089e-05 | 1.275599657e-05 | 1.267750001e-05 | 0.2490% | 0.8629% |
| D_1 | forward | 4.312450608e-05 | 4.31245061e-05 | +0.0000% | 4.31245061e-05 | 4.31245061e-05 | 4.274134804e-05 | 0.0000% | 0.8885% |
| B_1 | reversed | 3.721708026e-06 | 3.732120061e-06 | +0.2798% | 3.732120061e-06 | 3.66863644e-06 | 3.616366358e-06 | 1.7010% | 3.1016% |
| C_1 | reversed | 1.279440695e-05 | 1.278783113e-05 | -0.0514% | 1.278397987e-05 | 1.275281881e-05 | 1.267309677e-05 | 0.2738% | 0.8972% |
| D_1 | reversed | 4.312450607e-05 | 4.312389296e-05 | -0.0014% | 4.312389296e-05 | 4.312389296e-05 | 4.27417479e-05 | 0.0000% | 0.8862% |
| B_2 | forward | 3.987779942e-06 | 3.987779937e-06 | -0.0000% | 3.987779937e-06 | 3.892401779e-06 | 3.852976765e-06 | 2.3918% | 3.3804% |
| B_3 | forward | 3.331813874e-06 | 3.331825576e-06 | +0.0004% | 3.331825576e-06 | 3.260321093e-06 | 3.216732528e-06 | 2.1461% | 3.4544% |
| C_2 | forward | 1.432751015e-05 | 1.432476989e-05 | -0.0191% | 1.432464679e-05 | 1.430224439e-05 | 1.419983727e-05 | 0.1572% | 0.8721% |
| C_3 | forward | 1.412028905e-05 | 1.416480696e-05 | +0.3153% | 1.416085946e-05 | 1.406961578e-05 | 1.405013089e-05 | 0.6720% | 0.8096% |
| D_2 | forward | 3.693942156e-05 | 3.693942157e-05 | +0.0000% | 3.693942157e-05 | 3.693942157e-05 | 3.670830191e-05 | 0.0000% | 0.6257% |
| D_3 | forward | 3.27731728e-05 | 3.277317291e-05 | +0.0000% | 3.277317291e-05 | 3.277317291e-05 | 3.257381621e-05 | 0.0000% | 0.6083% |
| B_2 | reversed | 3.987779923e-06 | 3.987891567e-06 | +0.0028% | 3.987891567e-06 | 3.878812053e-06 | 3.855359115e-06 | 2.7353% | 3.3234% |
| B_3 | reversed | 3.331813817e-06 | 3.331825629e-06 | +0.0004% | 3.331825629e-06 | 3.268173167e-06 | 3.22355093e-06 | 1.9104% | 3.2497% |
| C_2 | reversed | 1.432751014e-05 | 1.432449813e-05 | -0.0210% | 1.432433832e-05 | 1.428915816e-05 | 1.427232288e-05 | 0.2467% | 0.3642% |
| C_3 | reversed | 1.412039118e-05 | 1.414336169e-05 | +0.1627% | 1.414199681e-05 | 1.407456703e-05 | 1.404989141e-05 | 0.4864% | 0.6609% |
| D_2 | reversed | 3.69394216e-05 | 3.693942155e-05 | -0.0000% | 3.693942155e-05 | 3.693942155e-05 | 3.661609858e-05 | 0.0000% | 0.8753% |
| D_3 | reversed | 3.277317288e-05 | 3.277317295e-05 | +0.0000% | 3.277317295e-05 | 3.277317295e-05 | 3.254380941e-05 | 0.0000% | 0.6999% |

Each cell below is the median [min, max] percent. Positive gains favor the row method.

| Method | Gain vs shared incumbent | Gain vs reviewed | Gain vs matched ordinary |
|---|---:|---:|---:|
| Ordinary | 0.0000 [0.0000, 0.0301] | -0.0000 [-0.2873, 0.0815] | — |
| Convexification | 0.2614 [0.0000, 2.7353] | 0.3124 [-0.0000, 2.7325] | 0.2447 [-0.0000, 2.7353] |
| Short lifting | 0.8807 [0.3642, 3.4544] | 0.8898 [0.3852, 3.4540] | 0.8733 [0.3631, 3.4544] |

Shared incumbent vs reviewed was 4/10/4 W/T/L. The median [min, max] cost was 0.0000 [-0.0514, 0.3153]%. The largest cost was 0.3153% on C_3 (forward). The largest improvement was 0.0514% on C_1 (reversed).

## Timings and deadline compliance

Durations are median [min, max] seconds. Matched charged time adds the measured shared upstream and one escape call. Official times include the complete live entry point in the course runner.

| Arm | Matched upstream | Matched escape | Matched charged | Matched ≤4.25 s / ≤5 s | Matched feasible | Official time | Official ≤4.25 s / ≤5 s | Official feasible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reviewed | 3.5707 [3.2640, 4.2437] | — | 3.5707 [3.2640, 4.2437] | 18/18 | 18/18 | 3.5537 [3.3071, 4.2426] | 9/9 | 9/9 |
| Ordinary | 2.7423 [2.5756, 2.7458] | 0.0129 [0.0114, 1.1657] | 2.7550 [2.5870, 3.9083] | 18/18 | 18/18 | 2.7572 [2.5836, 4.2199] | 9/9 | 9/9 |
| Convexification | 2.7423 [2.5756, 2.7458] | 1.4622 [1.0363, 1.4665] | 4.1929 [3.6124, 4.2098] | 18/18 | 18/18 | 4.1013 [3.7086, 4.2138] | 9/9 | 9/9 |
| Short lifting | 2.7423 [2.5756, 2.7458] | 1.4794 [1.4775, 1.4810] | 4.2212 [4.0548, 4.2264] | 18/18 | 18/18 | 4.2215 [4.0644, 4.2245] | 9/9 | 9/9 |

The shared escape cap was 1.5000 [1.5000, 1.5000] s. 54/54 escapes finished within their matched cap.

| Arm | Stage | Observations | Stage time (s) |
|---|---|---:|---:|
| Reviewed | initialize | 18 | 0.4816 [0.0998, 0.8948] |
| Reviewed | warmup (squared) | 18 | 0.0636 [0.0524, 0.1215] |
| Reviewed | gnc | 18 | 1.0415 [0.7543, 1.6059] |
| Reviewed | polish lm | 18 | 1.3879 [0.8421, 1.5561] |
| Reviewed | polish lbfgsb | 18 | 0.7135 [0.4673, 1.0851] |
| shared-upstream | initialize | 18 | 0.4949 [0.0891, 0.8875] |
| shared-upstream | warmup (squared) | 18 | 0.0624 [0.0497, 0.1206] |
| shared-upstream | gnc | 18 | 1.0469 [0.7619, 1.2066] |
| shared-upstream | polish lm | 18 | 0.6512 [0.3450, 0.8022] |
| shared-upstream | polish lbfgsb | 18 | 0.5649 [0.3306, 0.7845] |
| Ordinary | ordinary | 18 | 0.0103 [0.0091, 1.1611] |
| Ordinary | setup | 18 | 0.0017 [0.0013, 0.0030] |
| Ordinary | validation | 18 | 0.0009 [0.0007, 0.0015] |
| Convexification | alpha=0.25 | 18 | 0.2149 [0.2122, 0.2170] |
| Convexification | alpha=0.5 | 18 | 0.2156 [0.2139, 0.2171] |
| Convexification | alpha=1 | 18 | 1.0277 [0.6034, 1.0315] |
| Convexification | setup | 18 | 0.0016 [0.0013, 0.0028] |
| Convexification | validation | 18 | 0.0009 [0.0007, 0.0015] |
| Short lifting | setup | 18 | 0.0017 [0.0014, 0.0029] |
| Short lifting | curvature | 18 | 0.0321 [0.0272, 0.0527] |
| Short lifting | lift | 18 | 0.6458 [0.6356, 0.6497] |
| Short lifting | validation | 18 | 0.0009 [0.0007, 0.0015] |
| Short lifting | h/2 | 18 | 0.1558 [0.1518, 0.1567] |
| Short lifting | h/8 | 18 | 0.1596 [0.1557, 0.1619] |
| Short lifting | zero | 18 | 0.4813 [0.4737, 0.4855] |

## Official runner objectives

The shortened ordinary live check used a thin wrapper around the same upstream and ordinary finishing step. The other three ran their checked-in `solver(param, max_time)` entry points.

| Instance | Reviewed | Ordinary | Convexification | Short lifting |
|---|---:|---:|---:|---:|
| B_1 | 3.732118289e-06 | 3.732120049e-06 | 3.673192442e-06 | 3.614378034e-06 |
| C_1 | 1.279440705e-05 | 1.278282202e-05 | 1.27617243e-05 | 1.269675581e-05 |
| D_1 | 4.312450613e-05 | 4.312389302e-05 | 4.312389298e-05 | 4.282782094e-05 |
| B_2 | 3.98777994e-06 | 3.987891567e-06 | 3.892401782e-06 | 3.8665173e-06 |
| B_3 | 3.331813919e-06 | 3.331826215e-06 | 3.268208373e-06 | 3.237002322e-06 |
| C_2 | 1.432751014e-05 | 1.432433834e-05 | 1.428721483e-05 | 1.424460522e-05 |
| C_3 | 1.41203849e-05 | 1.416095734e-05 | 1.407034331e-05 | 1.404647995e-05 |
| D_2 | 3.69394216e-05 | 3.69394216e-05 | 3.693942155e-05 | 3.6694362e-05 |
| D_3 | 3.27731729e-05 | 3.277317317e-05 | 3.277317288e-05 | 3.254447756e-05 |

| Live comparison | W/T/L |
|---|---:|
| Ordinary vs Reviewed | 2/6/1 |
| Convexification vs Reviewed | 6/3/0 |
| Short lifting vs Reviewed | 9/0/0 |
| Convexification vs Ordinary | 6/3/0 |
| Short lifting vs Ordinary | 9/0/0 |
| Short lifting vs Convexification | 9/0/0 |

## Comparison with the preserved run

The ratios below compare independently timed cohorts with the same instances and arm orders. All starts are shared within each group. Deadline-driven runs can complete different numbers of evaluations across cohorts.

| Short lifting reduction against | Original median | All-fused median | All-fused min–max |
|---|---:|---:|---:|
| Reviewed | 0.8012% | 0.8898% | 0.3852%–3.4540% |
| Ordinary L-BFGS-B | 0.7831% | 0.8733% | 0.3631%–3.4544% |
| Planar convexification | 0.7196% | 0.7079% | 0.1178%–1.4248% |

## Compatibility

Both revisions ran the actual solver files through the official runner. All 18 calls returned exactly feasible points inside their internal deadline. The integrated 20-second solver and its dependencies are byte-identical to `ce08957`.

| 20-second Huber case | Checkpoint objective | Fused-task revision objective | Objective change | Time before / after (s) |
|---|---:|---:|---:|---:|
| B_1 | 3.64508456e-06 | 3.641585024e-06 | -0.0960% | 15.031 / 14.977 |
| C_1 | 1.262502491e-05 | 1.262502503e-05 | +0.0000% | 14.436 / 14.539 |
| D_1 | 4.272831871e-05 | 4.272831871e-05 | -0.0000% | 7.627 / 7.491 |

All six squared-loss pairs (A_1, A_2, A_3 at 5 and 20 seconds) returned bit-identical coordinates and equal objectives. The long Huber measurements use wall-clock cutoffs, so repeated calls can complete different amounts of work even with identical solver code.

## Verification

All 100 tests passed on `f343a4b`, including checks of fused upstream and recovery, matched ordinary polishing and nested invocation-local overrides. `8041449` is the same adapter revision that passed all 99 tests in the preserved run. The adapter, delegated escape and optimizer were checked byte for byte against that commit before timing. All 18 matched coordinate archives were independently rescored and checked for shared starts, matching caps, arm order and exact feasibility.

For a rerun, use a checkout of `f343a4b` and the original convexification checkout at `8041449`. Copy `run.py`, `ordinary_live.py`, and `one-thread.sh` from `results/short-lifting-fused-vs-8041449/` into a fresh directory under `results/`. Set `REVIEWED_SOURCE` and `CHECKPOINT_SOURCE` to directories extracted with `git archive 33d13e4` and `git archive ce08957`. In the new directory run `bash one-thread.sh matched`, `bash one-thread.sh live`, and `bash one-thread.sh compatibility` in that order. The original coordinate archives and test log remain in the original results directory. [Matched trials](short-lifting-matched.csv) · [Stage timings](../../../../experiments/short_lifting/measurements/fused/stages.csv) · [Official runner](short-lifting-live.csv) · [Compatibility](../../../../experiments/short_lifting/measurements/fused/compatibility.csv) · [Provenance](short-lifting-provenance.json)
