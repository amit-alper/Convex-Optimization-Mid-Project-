"""Refinement as pipeline steps: step(model, x, budget) -> x, as in the GNC pipeline's recipes.

Each step here takes the solver it runs as `local(model, x, rule, budget, max_iters=, tag=)` and a
weight rule `r -> w`. On this branch they are optimizers/edge_weighted_lm.local_solver() and
core/trust.graded_rule; in the GNC pipeline (branch feature/localization-solver) they are
optimizers/weighted_lm.weighted_lm and core/weights.w_for_loss or w_squared. Nothing here imports
either side, so the steps drop into that pipeline's step list unchanged:

    steps = [("trusted warmup", partial(trusted_warmup, local=local, trust=trust)),
             ("gnc", ...), ("polish lm", ...)]

The budget needs only remaining(), expired(), share(f) and offer(x, tag) (core/budget_lite.py
documents the protocol). A step never weights the graded polish: the pipeline's polish step
follows it.

    trusted_warmup     a few iterations of rule * trust: where the loss is not yet robust (the
                       squared warm-up), a suspect edge pulls less
    reweighted_cycles  recycling (trust_reweight) or pruning (prune_reweight) as one loop:
                       solve with weights, recompute the weights at the new x, repeat
"""

from core.trust import edge_scores, edge_trust, keep_mask, squared_rule, trusted_rule


WARMUP_ITERS = 5         # the GNC pipeline's warm-up length (gnc_v5 CONFIG warmup_iters)
CYCLES = 3
CYCLE_SHARE = 0.6        # share of the time left that all cycles together may use


def trusted_warmup(model, x, budget, *, local, trust, base_rule=None, iters=WARMUP_ITERS, tag="trusted warmup"):
    """`iters` iterations of local with the rule trust * base_rule (default: the squared loss).

    Under the squared loss a wrong edge's pull grows with its residual; trust bounds it from the
    start. trust=None runs the plain rule, for instances with nothing to distrust (core/trust.suspect_share).
    """
    rule = squared_rule() if base_rule is None else base_rule
    if trust is not None:
        rule = trusted_rule(rule, trust)
    return local(model, x, rule, budget, max_iters=iters, tag=tag)


def trust_reweight(context=None):
    """Recycling: soft trust weights, re-scored with the residuals at x (experiment 02, recycling)."""
    return lambda param, x: edge_trust(param, x, context=context)


def prune_reweight(context=None, rescore=True):
    """Pruning: 0/1 keep mask (each sensor keeps >= 3 edges). rescore=False keeps the first mask.

    Experiment 02 found re-scoring from positions unstable (it can lock a wrong basin in), so
    rescore=False ("prune once") is the safer choice.
    """
    first = {}

    def reweight(param, x):
        if x is None or not rescore:
            if "mask" not in first:
                first["mask"] = keep_mask(param, edge_scores(param, context=context))
            return first["mask"]
        return keep_mask(param, edge_scores(param, x, context=context))

    return reweight


def reweighted_cycles(model, x, budget, *, local, base_rule, reweight, cycles=CYCLES, share=CYCLE_SHARE,
                      iters=10 ** 9, tag="cycle"):
    """`cycles` solves of base_rule * weights, recomputing the weights at each new x.

    reweight(param, x) -> weights per edge; x=None asks for the weights before any solve. The
    cycles share `share` of the time left, in equal slices. The pipeline's graded polish follows.
    """
    weights = reweight(model.param, None)
    slice_share = share / max(cycles, 1)
    for cycle in range(cycles):
        if budget.expired():
            break
        fraction = slice_share / max(1.0 - cycle * slice_share, 1e-9)    # equal slices of the start time
        x = local(model, x, trusted_rule(base_rule, weights), budget.share(fraction), max_iters=iters,
                  tag=f"{tag} {cycle + 1}")
        if cycle + 1 < cycles and not budget.expired():
            weights = reweight(model.param, x)
    return x
