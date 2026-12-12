# Outlier ensemble

Branch `refinemnt_and_graph_sturtcure`. Analysis only: no solver uses it yet.

Each measured edge gets a score from several independent *detectors*. The ensemble combines them
into one score in [0, 1] (1 = likely a wrong distance), a category, and a weight a solver can use.
There is no ground truth, so detectors are judged against each other, and solvers built on the
weights are judged only by the official objective against the two baselines.

## How it works

```
EdgeContext(param, x=None)        instance + cached triangles/degrees + optional positions
        |
DETECTORS (registry.py)           each: detector(ctx) -> (m,) scores in [0, 1], nan = no opinion
        |
score_edges(ctx, names, weights)  weighted mean of the detectors that voted (or max)
        |
EdgeScores
  .table        (m, k) per-detector scores
  .combined     (m,) ensemble score; 0.5 where every detector abstained
  .categories() trusted < 0.3 <= uncertain < 0.7 <= suspect
  .weights()    floor + (1 - floor) * (1 - combined) ** power, never 0
```

```python
from outliers.context import EdgeContext
from outliers.ensemble import score_edges

scores = score_edges(EdgeContext(param))
weights = scores.weights(floor=0.05)
```

Weights never reach 0: dropping suspect edges breaks rigidity (docs/graph-analysis.md).

## Detectors

| Name | Needs | Score | Weight |
|---|---|---|---|
| `triangle_violation` | distances | fraction of the edge's triangles that violate the triangle inequality | 0.5 |
| `triangle_blame` | distances | iterative blame sharing (AlphaFold-style triangle update): high only if the edge is often in violated triangles and takes most of the blame there | 0.5 |
| `beyond_range` | distances | longer than the estimated radio range R: 0 at R, 1 at 1.1 R; abstains at or below R | 1.0 |
| `large_residual` | positions | \|r\| / (2 delta), clipped to 1; abstains without positions | 0.5 |

The two triangle detectors read the same evidence, so each counts half. `large_residual` is only
as good as the positions behind it, and the baselines sit in wrong basins (they leave about half
the B-D edges above delta), so it starts at half weight.

## Add a detector

1. Write `def my_detector(ctx): ...` in a `solvers/outliers/<family>_detectors.py` file. Return a
   float array of shape `(ctx.m,)` with values in [0, 1], or nan where it has no opinion. Read
   `ctx.dist`, `ctx.edges`, `ctx.triangles`, `ctx.degrees`, `ctx.x`, `ctx.residuals`; do not
   modify them. Put new shared, expensive inputs on `EdgeContext` as a `cached_property`.
2. Add it to `DETECTORS` and `DEFAULT_WEIGHTS` in `solvers/outliers/registry.py`.
3. Add tests in `tests/test_outliers.py`. `DetectorContractTests` checks every registered detector
   automatically for shape, range, and not modifying the instance.
4. Run `python -B -m experiments.pipelines.outlier_report` and compare the rows.

Abstain (nan) rather than return 0 when the evidence says nothing: 0 means "looks correct" and
pulls the combined score down. For example, a short length is no evidence of a correct edge.

## Reading the report without ground truth

- **Votes**: share of edges the detector scored.
- **Rank agreement with ensemble**: Spearman correlation over the edges it scored.
- **Score >= 0.5 on too-long edges**: a correct distance cannot exceed the radio range, so edges
  longer than R are almost surely wrong. This is a recall check that needs no ground truth. It is
  trivially high for `beyond_range` itself.

## Findings (all 12 public instances)

```sh
.venv/bin/python -B -m experiments.pipelines.outlier_report > results/outlier-report.md
.venv/bin/python -B -m experiments.pipelines.outlier_report --only B_1.npz D_1.npz --solver solvers/baselines/mds_pgd.py > results/outlier-report-mds.md
```

- **The range estimate is consistent.** On A, R equals the longest edge, so `beyond_range` casts
  no votes (A has no wrong distances). On B-D the longest measurement is 2R within 10% on every
  instance, which suggests wrong distances spread over [0, 2R].
- **The share of too-long edges matches the stated error rates.** If wrong distances are spread
  evenly over [0, 2R], about half land above R: 15% for 30% wrong (B, C) and 20% for 40% wrong
  (D). The measured shares are 16-18% and 21-22%.
- **Triangles miss about a quarter of the clearly wrong edges.** `triangle_violation` scores
  >= 0.5 on only 61-69% of the too-long edges (B_1-D_1), and `triangle_blame` on 51-62%. The
  ensemble reaches 79-90%. The two signal families complement each other.
- **Ensemble categories:** A is 94-97% trusted. B and C are about 61% trusted and 15% suspect. D is
  about 49% trusted and 20% suspect. The suspect share is below the error rate, so the
  thresholds are conservative. Short wrong distances are hard: only the triangles see them.
- **Residuals from a baseline are a weak detector for now.** With MDS + PGD positions,
  `large_residual` scores 47-53% of the B-D edges >= 0.5, above the 30-40% error rate.

## Next ideas for detectors

- Short-edge evidence: in 2-D, few correct neighbors are closer than R/4 (about 6% of them), so a
  very short length is mild evidence of a wrong distance.
- Agreement between several solutions (milestone 3): an edge whose residual is large in every
  run is more suspect than one that is large in a single run.
- Calibration: synthetic instances with known truth, built to match the public statistics, would
  allow fitting detector weights. These are our own test data, never a substitute for the
  baseline comparison.
