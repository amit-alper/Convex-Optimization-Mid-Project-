# Short-lifting allocation results

Both passes used the prepared solver revision `74530a4`, seed 0, logical CPU 2 and one numerical-library thread. Each instance ran once in each of the six arm orders in each pass. Each arm computed its own incumbent under its reserved upstream time. Diagnostics collected stage timing and course scores in-process. The official pass ran the live solver entry points on fresh upstream starts.

## Recommendation

Keep **1.5 seconds** as the single general escape allocation. It earned the highest mean official course score across the three instances and six orders, with 63.89 points against 52.78 for 1.0 seconds and 47.22 for 2.0 seconds. It went 8/2/8 against 1.0 seconds and 10/3/5 against 2.0 seconds. It had the lowest official median on D_1 and on C_1, where its median was within the course tie tolerance of 1.0 seconds.

B_1 favored 2.0 seconds by official median, with 1.0 seconds close behind. The 1.5-second median was 0.404% above the 1.0-second median on B_1, 0.006% below it on C_1, and 0.035% below it on D_1. The equally weighted mean of those three percentage differences favored 1.0 seconds by about 0.121%. The diagnostics also gave 1.0 seconds a small course-score lead. The recommendation prioritizes official paired course performance across this panel.

Upstream medians were within 0.002% of one another on B_1. On C_1, 2.0 seconds started 0.141% worse than the control median and had the largest diagnostic escape gain. On D_1, 2.0 seconds started 0.081% better than the control median and had the smallest escape gain. The official rankings therefore reflect the full pipeline under each split. The ranges and order splits below show the variation across repeated runs.

## Final objectives and order variability

Each objective cell shows the median [min, max] across six runs. Spread is the full range divided by the median. The position medians use the two runs in which the arm occupied that slot, so timing and trajectory variation also contribute to differences between positions.

| Pass | Instance | Escape cap (s) | Final objective | Spread | First | Second | Third |
|---|---|---:|---:|---:|---:|---:|---:|
| Diagnostics | B_1 | 1.0 | 3.62914503e-06 [3.6158302e-06, 3.63675893e-06] | 0.577% | 3.63666527e-06 | 3.6274339e-06 | 3.62227479e-06 |
| Diagnostics | B_1 | 1.5 | 3.62621032e-06 [3.61751728e-06, 3.63889534e-06] | 0.590% | 3.63578053e-06 | 3.62820631e-06 | 3.61926951e-06 |
| Diagnostics | B_1 | 2.0 | 3.62224633e-06 [3.61944303e-06, 3.64462235e-06] | 0.695% | 3.63203269e-06 | 3.62224633e-06 | 3.6259728e-06 |
| Diagnostics | C_1 | 1.0 | 1.2700487e-05 [1.26672258e-05, 1.27250206e-05] | 0.455% | 1.26842061e-05 | 1.26870531e-05 | 1.27149813e-05 |
| Diagnostics | C_1 | 1.5 | 1.27038645e-05 [1.265822e-05, 1.27210788e-05] | 0.495% | 1.26834027e-05 | 1.27038645e-05 | 1.27023722e-05 |
| Diagnostics | C_1 | 2.0 | 1.26825364e-05 [1.26730609e-05, 1.26930148e-05] | 0.157% | 1.26866176e-05 | 1.26761213e-05 | 1.26847384e-05 |
| Diagnostics | D_1 | 1.0 | 4.27497844e-05 [4.27002245e-05, 4.28575833e-05] | 0.368% | 4.28068317e-05 | 4.27218566e-05 | 4.27386595e-05 |
| Diagnostics | D_1 | 1.5 | 4.27616689e-05 [4.2719597e-05, 4.28309451e-05] | 0.260% | 4.27238865e-05 | 4.27781997e-05 | 4.28128599e-05 |
| Diagnostics | D_1 | 2.0 | 4.28176213e-05 [4.27938109e-05, 4.2875319e-05] | 0.190% | 4.28136809e-05 | 4.2827758e-05 | 4.2834565e-05 |
| Official | B_1 | 1.0 | 3.6271174e-06 [3.61497442e-06, 3.63487085e-06] | 0.549% | 3.63041096e-06 | 3.61959737e-06 | 3.62944195e-06 |
| Official | B_1 | 1.5 | 3.64178317e-06 [3.60557409e-06, 3.65190334e-06] | 1.272% | 3.62873872e-06 | 3.62959367e-06 | 3.64545296e-06 |
| Official | B_1 | 2.0 | 3.62317337e-06 [3.60043022e-06, 3.64364822e-06] | 1.193% | 3.64171994e-06 | 3.62280503e-06 | 3.61007049e-06 |
| Official | C_1 | 1.0 | 1.2694754e-05 [1.26682514e-05, 1.27086307e-05] | 0.318% | 1.26790261e-05 | 1.26887423e-05 | 1.27022519e-05 |
| Official | C_1 | 1.5 | 1.26940557e-05 [1.26807849e-05, 1.27211819e-05] | 0.318% | 1.26903203e-05 | 1.26940557e-05 | 1.27038755e-05 |
| Official | C_1 | 2.0 | 1.27018015e-05 [1.26889326e-05, 1.27200743e-05] | 0.245% | 1.26950409e-05 | 1.26994249e-05 | 1.27135559e-05 |
| Official | D_1 | 1.0 | 4.28080012e-05 [4.27523267e-05, 4.28799749e-05] | 0.298% | 4.28778797e-05 | 4.27948017e-05 | 4.27679655e-05 |
| Official | D_1 | 1.5 | 4.27929136e-05 [4.27362646e-05, 4.2840392e-05] | 0.243% | 4.2746244e-05 | 4.27929136e-05 | 4.2833758e-05 |
| Official | D_1 | 2.0 | 4.28313381e-05 [4.27591448e-05, 4.29363788e-05] | 0.414% | 4.2829526e-05 | 4.27967786e-05 | 4.28823213e-05 |

## Win / tie / loss

The course's 0.01% relative objective tolerance applies to paired runs with the same instance and repeat. Course scores equally weight both rival comparisons in each group, all repeats, and all three instances.

| Pass | Instance | 1.0 vs 1.5 | 2.0 vs 1.5 | 2.0 vs 1.0 |
|---|---|---:|---:|---:|
| Diagnostics | B_1 | 3/0/3 | 2/1/3 | 4/0/2 |
| Diagnostics | C_1 | 3/0/3 | 4/0/2 | 4/0/2 |
| Diagnostics | D_1 | 4/0/2 | 2/0/4 | 1/0/5 |
| Diagnostics | All | 10/0/8 | 8/1/9 | 9/0/9 |
| Official | B_1 | 4/0/2 | 3/1/2 | 4/0/2 |
| Official | C_1 | 3/1/2 | 2/0/4 | 2/0/4 |
| Official | D_1 | 1/1/4 | 0/2/4 | 3/0/3 |
| Official | All | 8/2/8 | 5/3/10 | 9/0/9 |

| Pass | Order block | 1.0 vs 1.5 | 2.0 vs 1.5 | 2.0 vs 1.0 |
|---|---|---:|---:|---:|
| Diagnostics | Forward rotations | 4/0/5 | 3/1/5 | 6/0/3 |
| Diagnostics | Reverse rotations | 6/0/3 | 5/0/4 | 3/0/6 |
| Official | Forward rotations | 3/2/4 | 3/3/3 | 5/0/4 |
| Official | Reverse rotations | 5/0/4 | 2/0/7 | 4/0/5 |

| Pass | 1.0 s score | 1.5 s score | 2.0 s score |
|---|---:|---:|---:|
| Diagnostics | 52.78 | 50.00 | 50.00 |
| Official | 52.78 | 63.89 | 47.22 |

## Upstream quality and escape gain

The incumbent and escape gain are measured on the same diagnostics call. Positive change in incumbent objective means the median upstream point was worse than the control median. Positive escape gain means the escape lowered the objective from that run's own incumbent.

| Instance | Escape cap (s) | Upstream time (s) | Upstream objective | Change vs control median | Escape gain (%) | Improved by course tolerance |
|---|---:|---:|---:|---:|---:|---:|
| B_1 | 1.0 | 3.2156 [3.1736, 3.2437] | 3.73211834e-06 [3.73211831e-06, 3.7321184e-06] | -0.000% | 2.7591 [2.5551, 3.1159] | 6/6 |
| B_1 | 1.5 | 2.7439 [2.7436, 2.7449] | 3.73212015e-06 [3.73211956e-06, 3.7321215e-06] | +0.000% | 2.8378 [2.4979, 3.0708] | 6/6 |
| B_1 | 2.0 | 2.2438 [2.2415, 2.2450] | 3.73218246e-06 [3.72896648e-06, 3.73240273e-06] | +0.002% | 2.9080 [2.3455, 3.0207] | 6/6 |
| C_1 | 1.0 | 3.2433 [3.2425, 3.2450] | 1.27944253e-05 [1.27914545e-05, 1.27954781e-05] | +0.056% | 0.7272 [0.5194, 1.0023] | 6/6 |
| C_1 | 1.5 | 2.7429 [2.7414, 2.7449] | 1.27872816e-05 [1.27837433e-05, 1.27968157e-05] | +0.000% | 0.6729 [0.4950, 1.0664] | 6/6 |
| C_1 | 2.0 | 2.2437 [2.2417, 2.2451] | 1.28052756e-05 [1.27971475e-05, 1.2811772e-05] | +0.141% | 0.9472 [0.8791, 1.0468] | 6/6 |
| D_1 | 1.0 | 2.9988 [2.9573, 3.0495] | 4.31244541e-05 [4.31244541e-05, 4.31245078e-05] | -0.000% | 0.8689 [0.6188, 0.9837] | 6/6 |
| D_1 | 1.5 | 2.7432 [2.7038, 2.7446] | 4.31245823e-05 [4.31245061e-05, 4.31246595e-05] | +0.000% | 0.8415 [0.6811, 0.9393] | 6/6 |
| D_1 | 2.0 | 2.2443 [2.2430, 2.2448] | 4.30897028e-05 [4.30814025e-05, 4.31031602e-05] | -0.081% | 0.6293 [0.4794, 0.6918] | 6/6 |

Median diagnostics stage times in seconds across the 18 runs of each allocation.

| Cap (s) | Upstream | Setup | Curvature | Lift | h/2 | h/8 | Planar recovery | Validation | Escape total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 3.2156 | 0.0017 | 0.0332 | 0.4217 | 0.1001 | 0.1052 | 0.3159 | 0.0009 | 0.9802 |
| 1.5 | 2.7436 | 0.0019 | 0.0332 | 0.6467 | 0.1550 | 0.1606 | 0.4812 | 0.0009 | 1.4802 |
| 2.0 | 2.2440 | 0.0018 | 0.0335 | 0.8705 | 0.2103 | 0.2147 | 0.6428 | 0.0009 | 1.9797 |

## Deadline compliance and feasibility

| Pass | Escape cap (s) | Runtime (s) | Scored on time | Within 4.25 s | Raw return feasible | Escapes within effective cap | Clipped escape caps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Diagnostics | 1.0 | 4.1958 [3.9386, 4.2266] | 18/18 | 18/18 | 18/18 | 18/18 | 0 |
| Diagnostics | 1.5 | 4.2235 [4.1840, 4.2262] | 18/18 | 18/18 | 18/18 | 18/18 | 0 |
| Diagnostics | 2.0 | 4.2238 [4.1243, 4.2250] | 18/18 | 18/18 | 18/18 | 18/18 | 0 |
| Official | 1.0 | 4.2203 [3.8840, 4.2263] | 18/18 | 18/18 | 18/18 | — | — |
| Official | 1.5 | 4.2240 [4.1693, 4.2252] | 18/18 | 18/18 | 18/18 | — | — |
| Official | 2.0 | 4.2236 [4.1513, 4.2260] | 18/18 | 18/18 | 18/18 | — | — |

## Verification and reproduction

All 106 tests passed before the two benchmark passes. All 108 timed calls returned exactly feasible points within the 4.25-second internal deadline. All 54 diagnostic escapes finished within their effective caps. An audit verified the recorded clean revision, seed, split and six unique arm orders for each instance and mode. The run used Python 3.12.3, NumPy 2.5.5 and SciPy 1.18.1 on an Intel Core i7-13650HX.

[Reproduction commands](short-allocation-protocol.md) · [Diagnostics CSV](short-allocation-diagnostics.csv) · [Official runner CSV](short-allocation-official.csv)
