"""Ensemble outlier scoring of measured edges (NumPy/SciPy only, safe in solver files).

context.py              EdgeContext: the instance plus cached triangles, degrees, optional positions
triangle_detectors.py   triangle_violation, triangle_blame
length_detectors.py     beyond_range (estimated radio range)
residual_detectors.py   large_residual, geman_mcclure_residual (need positions)
registry.py             DETECTORS and DEFAULT_WEIGHTS; how to add a detector
ensemble.py             score_edges -> EdgeScores (combined score, categories, weights)
"""
