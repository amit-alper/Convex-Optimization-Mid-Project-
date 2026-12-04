"""Refinement schedules that compose initializers, outlier weights, and optimizers.

recycle.py   trust-weighted recycling (AlphaFold 2 style) ending in an official-objective polish
prune.py     the same loop with suspect edges removed instead of down-weighted
steps.py     both loops, and a trusted warm-up, as GNC-pipeline steps (model, x, budget) -> x
"""
