"""Trust-weighted recycling, after AlphaFold 2's recycling of its own output.

    weights = ensemble(graph detectors)                   no positions yet
    repeat CYCLES times:
        x = weighted LM from x with weights               a weighted solve
        weights = ensemble(graph detectors + residuals at x)   re-score with the new positions
    x = LM on the official objective from x               the polish the grader scores

Each cycle feeds the previous output back in, as AlphaFold does, and the residual detector
sharpens the trust as positions improve. Suspect edges are down-weighted, never removed.
Returns every stage's output so the caller can keep the best one by the official objective.

This is the deadline-based form used by trust_recycle.py and experiments 02-03. The same loop as
a pipeline step (model, x, budget) -> x is refinement/steps.reweighted_cycles.
"""

from time import perf_counter

from core.trust import GRAPH_DETECTORS, POSITION_DETECTORS, WEIGHT_FLOOR, WEIGHT_POWER, edge_trust
from optimizers.edge_weighted_lm import new_state, run_weighted_lm


RECYCLE_DETECTORS = POSITION_DETECTORS
CYCLES = 3
CYCLE_SHARE = 0.6        # share of the remaining time for the weighted cycles; the rest polishes


def edge_weights(param, x=None, floor=WEIGHT_FLOOR, power=WEIGHT_POWER):
    """Trust weights from the ensemble (core/trust.edge_trust); residual detector only with positions."""
    return edge_trust(param, x, floor=floor, power=power)


def recycle(param, x, deadline, weights, *, cycles=CYCLES, cycle_share=CYCLE_SHARE,
            record=None, time_offset=0.0):
    """Run the cycles and the polish from x until `deadline` (perf_counter time).

    Returns a list of (label, positions) for every stage, ending with the polished point.
    """
    state = new_state()
    stages = []
    started = perf_counter()
    cycle_time = cycle_share * max(0.0, deadline - started) / max(cycles, 1)

    def call(x, seconds, w):
        offset = time_offset + perf_counter() - started
        return run_weighted_lm(param, seconds, x0=x, edge_weights=w, state=state, record=record,
                               iteration_offset=state["iterations"], time_offset=offset)

    for cycle in range(cycles):
        seconds = min(cycle_time, deadline - perf_counter())
        if seconds <= state["trial_time"]:
            break
        x = call(x, seconds, weights)
        stages.append((f"cycle {cycle + 1}", x))
        if perf_counter() >= deadline:
            return stages
        weights = edge_weights(param, x)

    seconds = deadline - perf_counter()
    if seconds > state["trial_time"]:
        x = call(x, seconds, None)
        stages.append(("polish", x))
    return stages
