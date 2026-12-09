"""One perturb-and-repolish branch from a saved incumbent, shared by the incumbents and branches parts."""

from time import perf_counter, process_time

import numpy as np

from settings import STATE, load


def incumbent_state(instance):
    """(param, model, incumbent x, its official score, soft modes) saved by the incumbents part."""
    from core.derivatives import Model

    param = load(instance)
    saved = np.load(STATE / f"{instance}.npz")
    return param, Model(param), saved["incumbent"], float(saved["objective"]), saved["modes"]


def run_branch(instance, kind, strength, seed, state=None):
    """Perturb the incumbent, repolish it, and return the measurements (a CSV row)."""
    from core.budget import Budget
    from optimizers.perturb_repolish import perturb_jitter, perturb_modes, perturb_weights, repolish

    param, model, incumbent, score, modes = incumbent_state(instance) if state is None else state
    unit = float(np.median(param.dist))
    budget = Budget(model, 600.0, incumbent=(incumbent, score))

    cpu, wall = process_time(), perf_counter()
    if kind == "none":                 # control: repolish the incumbent itself
        moved = np.array(incumbent, dtype=float)
    elif kind == "weights":
        moved = perturb_weights(model, incumbent, budget, sigma=strength, seed=seed)
    elif kind == "modes":
        moved = perturb_modes(model, incumbent, modes, amplitude=strength * unit, seed=seed)
    else:
        moved = perturb_jitter(model, incumbent, amplitude=strength * unit, seed=seed)
    perturb_cpu = process_time() - cpu
    result = repolish(model, moved, budget)
    total_cpu, total_wall = process_time() - cpu, perf_counter() - wall

    free = param.free
    displacement = moved[free] - incumbent[free]
    branch_value = param.objective(result)
    return dict(instance=instance, kind=kind, strength=strength, seed=seed,
                perturb_rms=float(np.sqrt(np.mean(np.sum(displacement ** 2, axis=1)))) / unit,
                perturbed_objective=param.objective(moved), branch_objective=branch_value,
                incumbent_objective=score, gain_pct=100 * (score - branch_value) / score,
                kept_objective=budget.best_f, violation=param.violation(budget.best_x),
                perturb_cpu_s=perturb_cpu, cpu_s=total_cpu, wall_s=total_wall)
