# Measurement-graph report

Triangle tolerance 0 (relative slack). An edge is *flagged* when at least 0.5 of its triangles violate the triangle inequality. No ground truth is used.

## Connectivity

| Instance | Nodes | Edges | Anchors | Mean degree | Free nodes with degree <= q | Components | Max hops to anchor | Mean hops | Trilaterable from anchors | Trilaterable from seed triangle | Chain rounds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_1 | 64 | 387 | 4 | 12.1 | 0 | 1 | 3 | 1.5 | 0.0% | 100.0% | 9 |
| A_2 | 64 | 381 | 4 | 11.9 | 0 | 1 | 3 | 1.6 | 0.0% | 98.4% | 7 |
| A_3 | 64 | 414 | 4 | 12.9 | 0 | 1 | 3 | 1.6 | 0.0% | 98.4% | 5 |
| B_1 | 1500 | 11819 | 4 | 15.8 | 0 | 1 | 11 | 5.5 | 0.0% | 82.0% | 61 |
| B_2 | 1500 | 12006 | 4 | 16.0 | 0 | 1 | 10 | 5.3 | 0.0% | 100.0% | 64 |
| B_3 | 1500 | 10522 | 4 | 14.0 | 0 | 1 | 11 | 5.9 | 0.0% | 99.7% | 100 |
| C_1 | 2500 | 17668 | 12 | 14.1 | 0 | 1 | 13 | 5.2 | 0.0% | 98.5% | 86 |
| C_2 | 2500 | 19593 | 12 | 15.7 | 0 | 1 | 12 | 4.6 | 0.0% | 100.0% | 90 |
| C_3 | 2500 | 19830 | 12 | 15.9 | 0 | 1 | 16 | 5.6 | 0.0% | 98.8% | 72 |
| D_1 | 1500 | 11116 | 8 | 14.8 | 0 | 1 | 10 | 5.0 | 0.0% | 100.0% | 37 |
| D_2 | 1500 | 10163 | 8 | 13.6 | 0 | 1 | 11 | 4.9 | 0.0% | 99.7% | 48 |
| D_3 | 1500 | 9208 | 8 | 12.3 | 0 | 1 | 13 | 5.6 | 0.0% | 92.3% | 56 |

## Triangle inequality

| Instance | Triangles | Violated triangles | Edges in no triangle | Flagged edges | Largest component without flagged | Anchor-reachable without flagged | Trilaterable from seed without flagged | Chain rounds without flagged |
|---|---|---|---|---|---|---|---|---|
| A_1 | 1060 | 3.9% | 0.0% | 0.5% | 100.0% | 100.0% | 100.0% | 9 |
| A_2 | 995 | 6.9% | 0.0% | 1.6% | 100.0% | 100.0% | 98.4% | 8 |
| A_3 | 1129 | 4.3% | 0.0% | 0.0% | 100.0% | 100.0% | 98.4% | 5 |
| B_1 | 38756 | 38.4% | 0.1% | 28.8% | 99.9% | 99.9% | 77.7% | 84 |
| B_2 | 40035 | 38.6% | 0.0% | 29.3% | 99.7% | 99.7% | 94.9% | 88 |
| B_3 | 30676 | 38.3% | 0.2% | 30.3% | 99.1% | 99.1% | 20.6% | 28 |
| C_1 | 50805 | 39.0% | 0.1% | 31.1% | 99.4% | 99.5% | 25.5% | 54 |
| C_2 | 62924 | 39.3% | 0.0% | 30.4% | 99.8% | 99.8% | 56.0% | 89 |
| C_3 | 64815 | 38.2% | 0.0% | 29.4% | 99.6% | 99.6% | 56.8% | 70 |
| D_1 | 33895 | 45.2% | 0.0% | 41.9% | 99.6% | 99.6% | 19.5% | 22 |
| D_2 | 27761 | 43.9% | 0.1% | 40.6% | 98.9% | 98.9% | 7.1% | 14 |
| D_3 | 23251 | 45.2% | 0.2% | 43.8% | 97.9% | 97.9% | 2.7% | 12 |

## Solutions (5 s budget)

An *outlier edge* has |r| above Huber delta (or 3 robust standard deviations for the squared loss) at the projected solution.

| Instance | Solver | Objective | Outlier edges | Outliers among flagged | Outliers among unflagged | Objective share of flagged |
|---|---|---|---|---|---|---|
| A_1 | mds_pgd | 9.7158e-07 | 0.3% | 0.0% | 0.3% | 0.3% |
| A_1 | levenberg_marquardt | 0.000227967 | 12.9% | 50.0% | 12.7% | 1.2% |
| A_2 | mds_pgd | 1.25413e-06 | 0.0% | 0.0% | 0.0% | 2.1% |
| A_2 | levenberg_marquardt | 0.000232109 | 10.8% | 66.7% | 9.9% | 8.5% |
| A_3 | mds_pgd | 1.25491e-06 | 0.5% | n/a | 0.5% | 0.0% |
| A_3 | levenberg_marquardt | 0.000462937 | 4.8% | n/a | 4.8% | 0.0% |
| B_1 | mds_pgd | 3.89608e-06 | 45.0% | 68.3% | 35.6% | 62.8% |
| B_1 | levenberg_marquardt | 4.54716e-06 | 53.9% | 71.6% | 46.8% | 54.9% |
| B_2 | mds_pgd | 4.18032e-06 | 44.9% | 68.9% | 34.9% | 63.9% |
| B_2 | levenberg_marquardt | 4.57331e-06 | 53.1% | 72.3% | 45.2% | 57.5% |
| B_3 | mds_pgd | 3.43605e-06 | 45.1% | 66.7% | 35.6% | 63.6% |
| B_3 | levenberg_marquardt | 3.63763e-06 | 49.5% | 68.3% | 41.2% | 60.1% |
| C_1 | mds_pgd | 1.55201e-05 | 47.3% | 67.5% | 38.2% | 57.8% |
| C_1 | levenberg_marquardt | 1.49759e-05 | 51.2% | 69.7% | 42.8% | 59.8% |
| C_2 | mds_pgd | 1.98086e-05 | 50.9% | 70.0% | 42.6% | 53.0% |
| C_2 | levenberg_marquardt | 1.70473e-05 | 53.7% | 71.7% | 45.8% | 58.4% |
| C_3 | mds_pgd | 1.85054e-05 | 50.2% | 70.3% | 41.9% | 54.9% |
| C_3 | levenberg_marquardt | 1.76185e-05 | 53.4% | 71.4% | 45.9% | 55.9% |
| D_1 | mds_pgd | 4.38739e-05 | 51.8% | 67.6% | 40.5% | 69.4% |
| D_1 | levenberg_marquardt | 4.72858e-05 | 56.6% | 68.7% | 47.8% | 64.9% |
| D_2 | mds_pgd | 3.75131e-05 | 50.6% | 66.2% | 39.9% | 68.6% |
| D_2 | levenberg_marquardt | 4.0941e-05 | 56.8% | 69.5% | 48.1% | 63.5% |
| D_3 | mds_pgd | 3.35395e-05 | 50.2% | 64.9% | 38.9% | 70.0% |
| D_3 | levenberg_marquardt | 3.75118e-05 | 54.2% | 66.3% | 44.9% | 65.0% |

## Agreement between solutions

Nodes are *apart* when their positions differ by more than the median measured distance.

| Instance | Pair | Median displacement | 90th pct displacement | Nodes apart | Mean hops (apart) | Mean hops (all free) | Flagged share of edges (apart) | Flagged share of edges (all free) |
|---|---|---|---|---|---|---|---|---|
| A_1 | mds_pgd vs levenberg_marquardt | 0.0452 | 0.176 | 10.0% | 1.5 | 1.5 | 6.7% | 0.8% |
| A_2 | mds_pgd vs levenberg_marquardt | 0.0702 | 0.227 | 13.3% | 1.4 | 1.6 | 1.6% | 1.5% |
| A_3 | mds_pgd vs levenberg_marquardt | 0.16 | 0.296 | 31.7% | 1.7 | 1.6 | 0.0% | 0.0% |
| B_1 | mds_pgd vs levenberg_marquardt | 0.0663 | 0.111 | 95.1% | 5.5 | 5.5 | 30.1% | 30.1% |
| B_2 | mds_pgd vs levenberg_marquardt | 0.0349 | 0.0666 | 81.7% | 5.4 | 5.3 | 30.4% | 30.1% |
| B_3 | mds_pgd vs levenberg_marquardt | 0.0473 | 0.0693 | 97.0% | 6.0 | 5.9 | 31.5% | 31.6% |
| C_1 | mds_pgd vs levenberg_marquardt | 0.0834 | 0.211 | 91.0% | 5.3 | 5.2 | 32.4% | 32.1% |
| C_2 | mds_pgd vs levenberg_marquardt | 0.21 | 0.275 | 96.9% | 4.6 | 4.6 | 31.4% | 31.3% |
| C_3 | mds_pgd vs levenberg_marquardt | 0.175 | 0.254 | 97.9% | 5.7 | 5.6 | 30.4% | 30.7% |
| D_1 | mds_pgd vs levenberg_marquardt | 0.105 | 0.203 | 87.3% | 5.1 | 5.0 | 42.6% | 42.5% |
| D_2 | mds_pgd vs levenberg_marquardt | 0.123 | 0.224 | 91.0% | 5.1 | 4.9 | 41.4% | 41.6% |
| D_3 | mds_pgd vs levenberg_marquardt | 0.238 | 0.416 | 97.3% | 5.7 | 5.6 | 44.8% | 44.9% |
