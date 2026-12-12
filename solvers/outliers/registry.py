"""The list of outlier detectors the ensemble knows about.

To add a detector:
  1. Write a function `my_detector(ctx) -> np.ndarray` in a file in this folder. It gets an
     EdgeContext (context.py) and returns one score per edge in [0, 1]: 0 = looks correct,
     1 = looks wrong, nan = no opinion on that edge. It must not modify ctx.
  2. Add it to DETECTORS below with a short name.
  3. Optionally give it a weight in DEFAULT_WEIGHTS (missing names get weight 1).
  4. Add a test in tests/test_outliers.py and look at it with experiments/pipelines/outlier_report.py.
"""

from outliers.length_detectors import beyond_range
from outliers.residual_detectors import geman_mcclure_residual, large_residual
from outliers.triangle_detectors import triangle_blame, triangle_violation


DETECTORS = {
    "triangle_violation": triangle_violation,
    "triangle_blame": triangle_blame,
    "beyond_range": beyond_range,
    "large_residual": large_residual,      # abstains unless positions are supplied
    "geman_mcclure_residual": geman_mcclure_residual,   # GNC's final weights; needs positions too
}

# Relative weights in the combined score. The two triangle detectors read the same triangles,
# so each counts half to avoid double-counting that evidence. large_residual is only as good as
# the positions it is given; the baselines leave about half the B-D edges above delta (wrong
# basins), so it starts at half weight. Raise it once the positions come from a better solve.
DEFAULT_WEIGHTS = {
    "triangle_violation": 0.5,
    "triangle_blame": 0.5,
    "beyond_range": 1.0,
    "large_residual": 0.5,
    "geman_mcclure_residual": 0.5,
}
