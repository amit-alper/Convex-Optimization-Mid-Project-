"""Shared math used by several optimizers.

derivatives.py: Model (residuals, gradient, Jacobian, Huber weights).
weighted.py:    WeightedModel, Model with a fixed weight per edge.
trust.py:       edge trust from the outlier ensemble, shaped for the GNC pipeline's seams.
budget_lite.py: stand-in for the GNC pipeline's Budget, for entry files and tests only.
"""
