"""Use one graph prior in initialization, squared warm-up and early GNC."""

from functools import partial
from math import log

import gnc_v5
from core.trust import edge_scores, trust_from_scores, trusted_rule
from core.weights import w_squared
from initialization.trust_aware import trust_aware_start
from refinement.steps import trusted_warmup


def trust_exponent(mu, initial_mu):
    """Fade from full trust at the initial mu to zero at mu=1 on a log scale."""
    return log(mu) / log(initial_mu) if mu > 1.0 and initial_mu > 1.0 else 0.0


def with_early_trust(build, *, trust_initializer=False, fade_gnc=True):
    """Wrap the Huber recipe and share its graph analysis within this invocation."""
    def recipe(model, max_time):
        initialize, steps = build(model, max_time)
        if model.param.loss != "huber":
            return initialize, steps

        cfg = gnc_v5.CONFIG
        local = partial(gnc_v5.weighted_lm, linear=cfg["linear"])
        scores = trust = None
        analysis_started = False

        def prepare_trust(budget):
            nonlocal scores, trust, analysis_started
            if not analysis_started and not budget.expired():
                analysis_started = True
                scores = edge_scores(model.param)
                if not budget.expired():
                    trust = trust_from_scores(scores)

        def start(m, budget):
            prepare_trust(budget)
            return trust_aware_start(m, budget, fallback=initialize, spread_min=cfg["spread_min"],
                                     scores=scores, trust=trust)

        def warmup(m, x, budget):
            prepare_trust(budget)
            if budget.expired():
                return x
            return trusted_warmup(m, x, budget, local=local, trust=trust,
                                  base_rule=w_squared(), iters=cfg["warmup_iters"], tag="warmup")

        def fade(rule, mu, initial_mu):
            if trust is None:
                return rule
            return trusted_rule(rule, trust ** trust_exponent(mu, initial_mu))

        replacements = {gnc_v5.WARMUP_STAGE: warmup}
        if fade_gnc:
            replacements[gnc_v5.GNC_STAGE] = gnc_v5.gnc_step(model, local, cfg, wrap_rule=fade)
        has_trusted_start = trust_initializer and model.param.q == 2
        return (start if has_trusted_start else initialize,
                [(name, replacements.get(name, step)) for name, step in steps])

    return recipe
