# 01 Graph structure and outliers

**Question.** Without ground truth, what do the measured distances say about wrong edges and connectivity, and can several outlier detectors find the wrong edges?

Parts: `graph_structure.py`, `outlier_ensemble.py`. Flow chart of every part: `results/graph-and-outliers/01-graph-and-outliers/figures/process.png` (made by `experiments/flowcharts.py`).

```sh
python -B experiments/graph-and-outliers/01-graph-and-outliers/run.py                  # all parts
python -B experiments/graph-and-outliers/01-graph-and-outliers/run.py --only graph_structure
python -B experiments/graph-and-outliers/01-graph-and-outliers/run.py --plot-only      # redraw from results/graph-and-outliers/01-graph-and-outliers/tables/
```

## Graph structure and baseline fit (`graph_structure.py`)

**Question.** Without ground truth, what do the measured distances say about wrong edges and
connectivity, and how well do the two baselines fit?

**Process.**
1. `experiments.pipelines.graph_report` on all 12 public instances. It uses the measured distances only; no
   solver runs. An edge is *flagged* when at least half of its triangles violate the triangle
   inequality.
2. The same report with both baselines run through the course runner at 5 s, to compare their
   residuals with the flags.
3. Trilateration chains grown from the best seed triangle (a node joins once it has 3 placed
   neighbors), over all edges and over the edges left after removing the flagged ones.

```sh
python -B experiments/graph-and-outliers/01-graph-and-outliers/run.py --only graph_structure              # about 3 minutes
python -B experiments/graph-and-outliers/01-graph-and-outliers/run.py --only graph_structure --plot-only
```

**Outputs** in `results/graph-and-outliers/01-graph-and-outliers/`:

| File | Made by |
|---|---|
| `tables/graph-properties.csv` | steps 1 and 3: flagged share, violated triangles, hops, chain coverage per instance |
| `tables/graph-report.md` | step 1: the full report |
| `tables/graph-report-baselines-5s.md` | step 2: report with both baselines at 5 s |
| `figures/flagged-vs-stated.png` | step 1: flagged share against the handout's wrong-distance rate |
| `figures/trilateration-coverage.png` | step 3: chain coverage with and without flagged edges |

**Result.**
- Flagged edges: 29-31% on B and C, 41-44% on D, 0-1.6% on A. The handout states 30%, 30%, 40%,
  and 0% wrong distances.
- Every graph is connected; nodes are up to 10-16 hops from the nearest anchor on B-D.
- Removing the flagged edges collapses trilateration coverage: to 3-20% on D and 21-95% on B and
  C, from 82-100% with all edges.
- Both baselines leave 45-57% of B-D edges with |r| > delta, against 30-40% wrong distances, and
  their positions differ by more than a median edge length on 81-98% of the nodes.

**Part conclusion.** Triangle flags are a usable outlier signal. Suspect edges should be down-weighted,
not removed. The baselines sit in wrong basins, which leaves room to beat them.

## Outlier ensemble (`outlier_ensemble.py`)

**Question.** Do several outlier detectors together catch more wrong edges than the triangle test
alone?

**Process.** `score_edges` with the three graph detectors (`triangle_violation`, `triangle_blame`,
`beyond_range`) on all 12 public instances; no solver runs. Edges longer than the estimated
radio range R are almost surely wrong, because correct distances cannot exceed it. The share of
those edges each detector scores >= 0.5 is a recall check that needs no ground truth.

```sh
python -B experiments/graph-and-outliers/01-graph-and-outliers/run.py --only outlier_ensemble              # a few seconds
python -B experiments/graph-and-outliers/01-graph-and-outliers/run.py --only outlier_ensemble --plot-only
```

**Outputs** in `results/graph-and-outliers/01-graph-and-outliers/`:

| File | Made by |
|---|---|
| `tables/detectors.csv` | R, too-long share, category shares, and each detector's recall per instance |
| `tables/outlier-report.md` | `experiments.pipelines.outlier_report`: the full per-detector report |
| `figures/edge-lengths.png` | histograms of measured lengths on A_1-D_1, colored by the ensemble's category, with R dashed |
| `figures/too-long-recall.png` | recall on too-long edges per detector, B-D |

**Result.**
- The histograms show the mechanism: correct lengths rise up to R and stop; on B-D a flat band
  of suspect edges runs from R to 2R, plus a pile of suspect edges at very short lengths. A has
  no edges past R.
- Too-long edges are 16-18% of B/C and 21-22% of D, about half the stated error rates, as
  expected if wrong distances spread evenly over [0, 2R].
- Recall on too-long edges: triangle_violation 61-70%, triangle_blame 46-63%, ensemble 79-90%.

**Part conclusion.** The ensemble beats each triangle detector on every B-D instance. The triangle
test alone misses about a third of the clearly wrong edges.

## Conclusion

Triangle flags track the stated wrong-distance rate, and the ensemble catches more of the clearly wrong edges than any single detector. Suspect edges should be down-weighted, not removed, because removing them breaks trilateration. The baselines sit in wrong basins, which leaves room to beat them.
