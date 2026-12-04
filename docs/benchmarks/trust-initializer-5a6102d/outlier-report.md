# Outlier-ensemble report

Detectors: triangle_violation, triangle_blame, beyond_range, large_residual, geman_mcclure_residual. Combination: mean. Triangle tolerance 0. Positions: no positions (position detectors abstain). Categories: trusted < 0.3 <= uncertain < 0.7 <= suspect.

## Ensemble categories

| Instance | Estimated range R | Too-long edges (> R) | Trusted | Uncertain | Suspect |
|---|---|---|---|---|---|
| B_1 | 0.0186 | 17.9% | 61.4% | 23.2% | 15.4% |

## Detectors

Edges longer than the estimated radio range are almost surely wrong, so the last column is a truth-free recall check (trivially high for beyond_range itself).

| Instance | Detector | Votes | Mean score | Score >= 0.5 (of votes) | Rank agreement with ensemble | Score >= 0.5 on too-long edges |
|---|---|---|---|---|---|---|
| B_1 | triangle_violation | 99.9% | 0.38 | 28.8% | 0.94 | 61.0% |
| B_1 | triangle_blame | 99.9% | 0.22 | 19.4% | 0.94 | 55.6% |
| B_1 | beyond_range | 17.9% | 0.83 | 81.3% | 0.54 | 81.3% |
| B_1 | large_residual | 0.0% | n/a | n/a | n/a | n/a |
| B_1 | geman_mcclure_residual | 0.0% | n/a | n/a | n/a | n/a |
| B_1 | ensemble | 100.0% | 0.33 | 24.9% | 1.00 | 79.0% |
