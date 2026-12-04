# Outlier-ensemble report

Detectors: triangle_violation, triangle_blame, beyond_range, large_residual. Combination: mean. Triangle tolerance 0. Positions: no positions (position detectors abstain). Categories: trusted < 0.3 <= uncertain < 0.7 <= suspect.

## Ensemble categories

| Instance | Estimated range R | Too-long edges (> R) | Trusted | Uncertain | Suspect |
|---|---|---|---|---|---|
| A_1 | 0.2731 | 0.0% | 96.4% | 3.6% | 0.0% |
| A_2 | 0.2837 | 0.0% | 94.0% | 5.8% | 0.3% |
| A_3 | 0.2751 | 0.0% | 96.6% | 3.4% | 0.0% |
| B_1 | 0.0186 | 17.9% | 61.4% | 23.2% | 15.4% |
| B_2 | 0.0194 | 16.3% | 60.5% | 24.1% | 15.4% |
| B_3 | 0.0181 | 15.9% | 61.3% | 23.1% | 15.6% |
| C_1 | 0.0357 | 15.9% | 61.0% | 23.6% | 15.4% |
| C_2 | 0.0374 | 16.3% | 60.5% | 23.7% | 15.8% |
| C_3 | 0.0373 | 16.2% | 61.5% | 23.5% | 15.0% |
| D_1 | 0.0573 | 21.3% | 48.3% | 31.8% | 19.9% |
| D_2 | 0.0548 | 20.6% | 50.7% | 30.2% | 19.1% |
| D_3 | 0.0518 | 22.0% | 48.0% | 32.0% | 19.9% |

## Detectors

Edges longer than the estimated radio range are almost surely wrong, so the last column is a truth-free recall check (trivially high for beyond_range itself).

| Instance | Detector | Votes | Mean score | Score >= 0.5 (of votes) | Rank agreement with ensemble | Score >= 0.5 on too-long edges |
|---|---|---|---|---|---|---|
| A_1 | triangle_violation | 100.0% | 0.04 | 0.5% | 1.00 | n/a |
| A_1 | triangle_blame | 100.0% | 0.04 | 0.8% | 0.76 | n/a |
| A_1 | beyond_range | 0.0% | n/a | n/a | n/a | n/a |
| A_1 | large_residual | 0.0% | n/a | n/a | n/a | n/a |
| A_1 | ensemble | 100.0% | 0.04 | 0.0% | 1.00 | n/a |
| A_2 | triangle_violation | 100.0% | 0.06 | 1.6% | 0.91 | n/a |
| A_2 | triangle_blame | 100.0% | 0.05 | 2.4% | 0.96 | n/a |
| A_2 | beyond_range | 0.0% | n/a | n/a | n/a | n/a |
| A_2 | large_residual | 0.0% | n/a | n/a | n/a | n/a |
| A_2 | ensemble | 100.0% | 0.06 | 0.8% | 1.00 | n/a |
| A_3 | triangle_violation | 100.0% | 0.04 | 0.0% | 0.94 | n/a |
| A_3 | triangle_blame | 100.0% | 0.04 | 0.7% | 0.81 | n/a |
| A_3 | beyond_range | 0.0% | n/a | n/a | n/a | n/a |
| A_3 | large_residual | 0.0% | n/a | n/a | n/a | n/a |
| A_3 | ensemble | 100.0% | 0.04 | 0.0% | 1.00 | n/a |
| B_1 | triangle_violation | 99.9% | 0.38 | 28.8% | 0.94 | 61.0% |
| B_1 | triangle_blame | 99.9% | 0.22 | 19.4% | 0.94 | 55.6% |
| B_1 | beyond_range | 17.9% | 0.83 | 81.3% | 0.54 | 81.3% |
| B_1 | large_residual | 0.0% | n/a | n/a | n/a | n/a |
| B_1 | ensemble | 100.0% | 0.33 | 24.9% | 1.00 | 79.0% |
| B_2 | triangle_violation | 100.0% | 0.37 | 29.3% | 0.95 | 67.1% |
| B_2 | triangle_blame | 100.0% | 0.22 | 19.6% | 0.96 | 61.9% |
| B_2 | beyond_range | 16.3% | 0.89 | 88.1% | 0.37 | 88.1% |
| B_2 | large_residual | 0.0% | n/a | n/a | n/a | n/a |
| B_2 | ensemble | 100.0% | 0.32 | 25.1% | 1.00 | 86.9% |
| B_3 | triangle_violation | 99.8% | 0.37 | 30.4% | 0.95 | 68.5% |
| B_3 | triangle_blame | 99.8% | 0.22 | 19.3% | 0.95 | 60.6% |
| B_3 | beyond_range | 15.9% | 0.90 | 89.2% | 0.38 | 89.2% |
| B_3 | large_residual | 0.0% | n/a | n/a | n/a | n/a |
| B_3 | ensemble | 100.0% | 0.32 | 25.2% | 1.00 | 87.1% |
| C_1 | triangle_violation | 99.9% | 0.38 | 31.1% | 0.95 | 69.0% |
| C_1 | triangle_blame | 99.9% | 0.22 | 19.9% | 0.95 | 62.3% |
| C_1 | beyond_range | 15.9% | 0.89 | 88.3% | 0.41 | 88.3% |
| C_1 | large_residual | 0.0% | n/a | n/a | n/a | n/a |
| C_1 | ensemble | 100.0% | 0.32 | 25.5% | 1.00 | 87.1% |
| C_2 | triangle_violation | 100.0% | 0.38 | 30.4% | 0.95 | 69.6% |
| C_2 | triangle_blame | 100.0% | 0.22 | 19.9% | 0.96 | 62.8% |
| C_2 | beyond_range | 16.3% | 0.90 | 88.7% | 0.39 | 88.7% |
| C_2 | large_residual | 0.0% | n/a | n/a | n/a | n/a |
| C_2 | ensemble | 100.0% | 0.33 | 25.5% | 1.00 | 87.2% |
| C_3 | triangle_violation | 100.0% | 0.37 | 29.4% | 0.95 | 67.7% |
| C_3 | triangle_blame | 100.0% | 0.22 | 19.3% | 0.95 | 62.4% |
| C_3 | beyond_range | 16.2% | 0.88 | 86.8% | 0.44 | 86.8% |
| C_3 | large_residual | 0.0% | n/a | n/a | n/a | n/a |
| C_3 | ensemble | 100.0% | 0.32 | 24.4% | 1.00 | 85.2% |
| D_1 | triangle_violation | 100.0% | 0.44 | 41.9% | 0.91 | 65.8% |
| D_1 | triangle_blame | 100.0% | 0.26 | 23.9% | 0.93 | 50.6% |
| D_1 | beyond_range | 21.3% | 0.92 | 91.2% | 0.30 | 91.2% |
| D_1 | large_residual | 0.0% | n/a | n/a | n/a | n/a |
| D_1 | ensemble | 100.0% | 0.39 | 35.4% | 1.00 | 89.5% |
| D_2 | triangle_violation | 99.9% | 0.43 | 40.7% | 0.92 | 66.4% |
| D_2 | triangle_blame | 99.9% | 0.25 | 23.5% | 0.93 | 50.5% |
| D_2 | beyond_range | 20.6% | 0.92 | 91.1% | 0.30 | 91.1% |
| D_2 | large_residual | 0.0% | n/a | n/a | n/a | n/a |
| D_2 | ensemble | 100.0% | 0.38 | 34.4% | 1.00 | 89.6% |
| D_3 | triangle_violation | 99.8% | 0.44 | 43.9% | 0.90 | 63.6% |
| D_3 | triangle_blame | 99.8% | 0.26 | 24.2% | 0.92 | 45.9% |
| D_3 | beyond_range | 22.0% | 0.90 | 88.3% | 0.40 | 88.3% |
| D_3 | large_residual | 0.0% | n/a | n/a | n/a | n/a |
| D_3 | ensemble | 100.0% | 0.40 | 36.3% | 1.00 | 86.8% |
