"""Shared models, weight rules and budget interfaces.

derivatives.py: Model (residuals, gradient, Jacobian, Huber weights).
weighted.py:    WeightedModel, Model with a fixed weight per edge.
weights.py:     IRLS weight rules for the GNC pipeline.
trust.py:       edge trust and weight rules for the research controls.
budget.py:      deadline and best feasible point for the GNC pipeline.
pipeline.py:    start and optimization steps run under one Budget.
budget_lite.py: compatibility budget for standalone trust and refinement tests.
"""
