# 01 Graph structure and baseline fit

**Question.** Without ground truth, what do the measured distances say about wrong edges and
connectivity, and how well do the two baselines fit?

**Process.**
1. `pipelines.graph_report` on all 12 public instances. It uses the measured distances only; no
   solver runs. An edge is *flagged* when at least half of its triangles violate the triangle
   inequality.
2. The same report with both baselines run through the course runner at 5 s, to compare their
   residuals with the flags.
3. Trilateration chains grown from the best seed triangle (a node joins once it has 3 placed
   neighbors), over all edges and over the edges left after removing the flagged ones.

```sh
python -B experiments/01-graph-structure/run.py              # about 3 minutes
python -B experiments/01-graph-structure/run.py --plot-only
```

**Outputs** in `results/01-graph-structure/`:

| File | Made by |
|---|---|
| `figures/process.png` | `experiments/flowcharts.py`: flow chart of this experiment's process |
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

**Conclusion.** Triangle flags are a usable outlier signal. Suspect edges should be down-weighted,
not removed. The baselines sit in wrong basins, which leaves room to beat them.
