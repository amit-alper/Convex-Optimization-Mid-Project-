"""Experimental two-mode initialization for the reviewed bounded lifting escape."""

from time import perf_counter

import numpy as np

from optimizers import dimension_lifting as height


def independent_pair(modes):
    """Select two verified eigenvectors with numerically independent directions."""
    first = None
    for mode in modes:
        if not mode.verified:
            continue
        if first is None:
            first = mode
            continue
        cosine = np.dot(first.vector, mode.vector) / (np.linalg.norm(first.vector) * np.linalg.norm(mode.vector))
        if abs(cosine) < 1 - 1e-8:
            return first, mode
    return None


def seed_two_modes(param, x, pair, incumbent, deadline, report):
    """Match free-node RMS radial displacement to the actual downhill 3D reference seed."""
    if perf_counter() >= deadline:
        report["lift_stop"] = "work deadline"
        return None, None
    reference, _ = height.seed_height(param, x, pair[0], incumbent, deadline)
    if reference is None:
        report["lift_stop"] = "no on-time downhill 3D reference seed"
        return None, None
    reference_norm = np.linalg.norm(reference[param.free, 2])
    directions = np.column_stack([mode.vector / np.linalg.norm(mode.vector) for mode in pair])
    report["selected_rayleigh"] = [mode.rayleigh for mode in pair]
    report["mode_cosine"] = float(directions[:, 0] @ directions[:, 1])
    heights = directions * (reference_norm / np.sqrt(2.))
    heights *= min(1., height.HEIGHT_LIMIT / np.max(np.abs(heights)))
    report["reference_height_norm"] = float(reference_norm)
    for attempt in range(16):
        if perf_counter() >= deadline:
            break
        seed = np.zeros((param.n, 4))
        seed[:, :2] = x
        seed[param.free, 2:] = heights
        scored = height.score_before(param.objective, seed, deadline)
        if scored is None:
            break
        if scored[0] < incumbent:
            report["joint_seed_halvings"] = attempt
            return seed, scored[0]
        heights *= .5
    report["lift_stop"] = "no on-time downhill joint seed"
    return None, None


def prepare_4d(model, x, incumbent, deadline, report, *, optimize=height.optimize_lifted):
    """Use the same eigensolve, verification, stage clocks and optimizer as the 3D arm."""
    started = perf_counter()
    cutoff = min(deadline, started + height.CURVATURE_CAP_S)
    if started >= cutoff:
        report.update(curvature_stop="curvature deadline", lift_stop="work deadline")
        return [], None
    hessian = height.grounded_height_hessian(model, x)
    modes, stop = height.smallest_modes(hessian, cutoff)
    height.verify_modes(model.param, x, incumbent, hessian, modes, cutoff)
    pair = independent_pair(modes)
    report.update(curvature_stop=stop, curvature_s=perf_counter() - started,
                  coincident=hessian.coincident, cusp_edges=len(hessian.cusp_edges),
                  verified_modes=sum(m.verified for m in modes))
    if pair is None:
        report["lift_stop"] = "two independent verified negative modes unavailable"
        return modes, None
    started = perf_counter()
    if started >= deadline:
        report["lift_stop"] = "work deadline"
        return modes, None
    cutoff = started + height.LIFT_SHARE * (deadline - started)
    seed, score = seed_two_modes(model.param, x, pair, incumbent, cutoff, report)
    report["lift_seed_objective"] = score
    if seed is None:
        report["lift_s"] = perf_counter() - started
        return modes, None
    lifted, value, evaluations, stop = optimize(model, seed, score, cutoff)
    report.update(lift_s=perf_counter() - started, lift_objective=value,
                  lift_evaluations=evaluations, lift_stop=stop)
    return modes, lifted
