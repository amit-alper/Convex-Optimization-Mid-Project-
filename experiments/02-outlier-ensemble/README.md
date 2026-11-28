# 02 Outlier ensemble

**Question.** Do several outlier detectors together catch more wrong edges than the triangle test
alone?

**Process.** `score_edges` with the three graph detectors (`triangle_violation`, `triangle_blame`,
`beyond_range`) on all 12 public instances; no solver runs. Edges longer than the estimated
radio range R are almost surely wrong, because correct distances cannot exceed it. The share of
those edges each detector scores >= 0.5 is a recall check that needs no ground truth.

```sh
python -B experiments/02-outlier-ensemble/run.py              # a few seconds
python -B experiments/02-outlier-ensemble/run.py --plot-only
```

**Outputs** in `results/02-outlier-ensemble/`:

| File | Made by |
|---|---|
| `figures/process.png` | `experiments/flowcharts.py`: flow chart of this experiment's process |
| `tables/detectors.csv` | R, too-long share, category shares, and each detector's recall per instance |
| `tables/outlier-report.md` | `pipelines.outlier_report`: the full per-detector report |
| `figures/edge-lengths.png` | histograms of measured lengths on A_1-D_1, colored by the ensemble's category, with R dashed |
| `figures/too-long-recall.png` | recall on too-long edges per detector, B-D |

**Result.**
- The histograms show the mechanism: correct lengths rise up to R and stop; on B-D a flat band
  of suspect edges runs from R to 2R, plus a pile of suspect edges at very short lengths. A has
  no edges past R.
- Too-long edges are 16-18% of B/C and 21-22% of D, about half the stated error rates, as
  expected if wrong distances spread evenly over [0, 2R].
- Recall on too-long edges: triangle_violation 61-70%, triangle_blame 46-63%, ensemble 79-90%.

**Conclusion.** The ensemble beats each triangle detector on every B-D instance. The triangle
test alone misses about a third of the clearly wrong edges.
