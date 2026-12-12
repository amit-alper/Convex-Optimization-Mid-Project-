# Measurement-graph analysis (milestone 1)

Branch `refinemnt_and_graph_sturtcure`. Analysis only: no solver changed.

There is no ground truth in the public instances (`x_true` is removed). The official objective
against `solvers/baselines/mds_pgd.py` and `solvers/baselines/levenberg_marquardt.py` is the only score. Everything
below uses the edge list, measured distances, and anchors, and serves to explain and guide
solvers, not to grade them.

## Reproduce

```sh
.venv/bin/python -B -m experiments.pipelines.graph_report > results/graph-report.md
.venv/bin/python -B -m experiments.pipelines.graph_report --solvers solvers/baselines/mds_pgd.py solvers/baselines/levenberg_marquardt.py --run short > results/graph-report-short.md
.venv/bin/python -B -m unittest tests.test_graph -v
```

The first command takes about a second. The second runs both baselines on all 12 instances with
the 5 s budget through the course runner (a few minutes).

## Findings

### Triangle violations track the wrong-distance rate

| Type | Handout wrong distances | Violated triangles | Flagged edges (>= 50% of triangles violated) |
|---|---|---|---|
| A | 0% | 4–7% | 0–1.6% |
| B | 30% | 38% | 29–30% |
| C | 30% | 38–39% | 29–31% |
| D | 40% | 44–45% | 41–44% |

The share of flagged edges is within about 2 points of the stated wrong-distance rate on every
instance. That is a match in proportion only; without ground truth we cannot check individual
edges. Almost every edge (>= 99.8%) lies in at least one triangle, so almost every edge gets a
score. Violated triangles in type A (no wrong distances) come from 1% noise on nearly flat
triangles, so a nonzero `--tolerance` is worth exploring.

Blame is shared: a wrong edge also raises the violated fraction of the edges it forms triangles
with. With about 10 triangles per edge this mostly washes out, but an iterative score that
discounts violations already explained by a suspect edge (AlphaFold-style triangle updates) is
the natural next step.

### Connectivity is fine; anchors are far and chains are long

- Every graph is connected, and no free node has degree <= 2 (no trivial flips).
- B–D nodes are up to 10–16 hops from the nearest anchor (mean about 5).
- No free node has three anchor neighbors, so trilateration from the anchors alone places
  nothing (0% everywhere). From the best seed triangle, trilateration reaches 82–100% of the nodes,
  but needs 37–100 rounds on B–D, so errors accumulate along long chains.
- Dropping the flagged edges keeps the graph connected (largest component >= 97.9%) but breaks
  trilateration: coverage falls to 3–20% on D and 21–95% on B and C. Flagged edges include good
  ones, and the rest are too sparse to be rigid. **Down-weight suspect edges instead of
  deleting them.**

### Both baselines fit far more outliers than the data contain

At 5 s, the baselines leave 45–57% of B–D edges with |r| > delta, against about 30–40% wrong
distances. Flagged edges are outliers more often (65–72%) than unflagged ones (35–49%), and
flagged edges carry 53–70% of the objective. Both baselines therefore leave many trustworthy
edges unfit, which points to wrong basins (folds, mirror images) rather than noise. That gap is
the room for improvement.

### The baselines disagree almost everywhere on B–D

The two baselines' positions differ by more than the median measured distance for 81–98% of the
free nodes on B–D (median displacement 2.5–5 median edge lengths). Disagreement does not
concentrate on far-from-anchor or high-flag nodes at this threshold; it is global. On A they
mostly agree, and MDS + PGD reaches objectives about 200 times lower than LM.

## Ideas this motivates (milestones 2 and 3)

1. Edge trust from triangles, refined iteratively, used as weights in a recycled solve, always
   finished on the unweighted official objective.
2. Initialization that respects trust: MDS on trusted shortest paths, or trilateration from a seed
   triangle over trusted edges, then anchor alignment.
3. Several starts ranked by objective, and node confidence from agreement between them.
