"""Matched recovery-only arms from saved lifted layouts."""

from time import perf_counter, thread_time

import numpy as np

from optimizers import dimension_lifting as lift
from optimizers import height_recovery as recovery
from optimizers.lbfgsb import lbfgsb

WINDOW = 5.
POLISH_SECONDS = 3.
LIFTED_SECONDS = WINDOW - POLISH_SECONDS - 2 * recovery.FINAL_RESERVE_S
ARMS = ("simultaneous", "sequential", "reference")


class CountedModel(recovery.PlanarModel):
    """Count separate course scores and planar gradients. The lifted optimizer counts fused calls."""
    def __init__(self, param):
        super().__init__(param)
        self.scores = self.gradients = 0

    def objective(self, x):
        self.scores += 1
        return super().objective(x)

    def gradient(self, x):
        self.gradients += 1
        return super().gradient(x)


def rotate_heights(x, free):
    # Uncentered SVD about the anchored zero plane. Centering would translate anchors.
    _, singular, vt = np.linalg.svd(x[free, 2:], full_matrices=False)
    rotated = x.copy()
    rotated[:, 2:] = x[:, 2:] @ vt.T
    if recovery.peak_height(rotated) > lift.HEIGHT_LIMIT:
        raise ValueError("Principal-axis rotation exceeds the height box")
    return rotated, singular, vt.T


def weak_stage(model, current, bound, label, deadline, optimize):
    """Shrink only the weak coordinate, or remove it and optimize the exact 3D restriction."""
    drop = label == "drop-to-3d"
    seed = current[:, :3].copy() if drop else current.copy()
    if not drop:
        peak = float(np.max(np.abs(seed[:, 3])))
        if peak > bound:
            seed[:, 3] *= bound / peak
            np.clip(seed[:, 3], -bound, bound, out=seed[:, 3])
    caps = lift.HEIGHT_LIMIT if drop else [lift.HEIGHT_LIMIT, bound]
    scored = lift.score_before(model.objective, seed, deadline)
    if scored is None:
        return current, dict(stage=label, seed_objective=None, objective=None, evaluations=0,
                             stop="seed reached deadline")
    best, value, calls, stop = optimize(model, seed, scored[0], deadline, height_limit=caps)
    return best, dict(stage=label, seed_objective=scored[0], objective=value, evaluations=calls, stop=stop)


def run_arm(param, bounded, incumbent, incumbent_score, arm):
    if arm not in ARMS or bounded.shape != (param.n, 3 if arm == "reference" else 4):
        raise ValueError("Unexpected arm or archived dimension")
    model = CountedModel(param)
    stages, states = [], {}
    cpu_start = thread_time()
    start = perf_counter()
    end = start + WINDOW
    current = bounded
    value = model.objective(current)
    report = dict(arm=arm, initial_objective=value, incumbent_objective=incumbent_score, stages=stages)
    sequential = arm == "sequential"
    if sequential:
        t = perf_counter()
        current, singular, rotation = rotate_heights(current, param.free)
        rotated = model.objective(current)
        if not np.isclose(rotated, value, rtol=1e-12, atol=0):
            raise ValueError("SVD changed the unweighted objective before reduction")
        report["rotation"] = dict(before=value, after=rotated, runtime_s=perf_counter()-t,
                                  singular_values=singular.tolist(), matrix=rotation.tolist())
        states["rotated"] = current
        value = rotated
        weak_peak = float(np.max(np.abs(current[:, 3])))

    labels = (["weak-half", "weak-eighth", "drop-to-3d"] if sequential else []) + ["h-half", "h-eighth"]
    for index, label in enumerate(labels, 1):
        # Unused time can roll over between lifted stages only.
        cutoff = start + LIFTED_SECONDS * index / len(labels)
        before, stage_start, nscore = value, perf_counter(), model.scores
        def capture(planar, seed, score, deadline, *, height_limit):
            states[label + "-seed"] = seed
            return lift.optimize_lifted(planar, seed, score, deadline, height_limit=height_limit)

        if label in ("weak-half", "weak-eighth", "drop-to-3d"):
            bound = {"weak-half": weak_peak / 2, "weak-eighth": weak_peak / 8, "drop-to-3d": 0.}[label]
            current, stage = weak_stage(model, current, bound, label, cutoff, capture)
            caps = [lift.HEIGHT_LIMIT] if label == "drop-to-3d" else [lift.HEIGHT_LIMIT, bound]
        else:
            if label == "h-half":
                strong_or_joint_peak = recovery.peak_height(current)
            bound = strong_or_joint_peak / (2 if label == "h-half" else 8)
            current, stage = recovery.positive_stage(model, current, bound, label, cutoff, optimize=capture)
            caps = [bound] * (current.shape[1] - 2)
        stage.update(before=before, height_caps=caps, cutoff_s=cutoff-start,
                     runtime_s=perf_counter()-stage_start, separate_scores=model.scores-nscore)
        stages.append(stage)
        if stage["objective"] is None:
            report["incomplete_stage"] = label
            break
        value = stage["objective"]
        states[label + "-best"] = current

    # The native zero stage owns its planar candidates. Keep the official incumbent separately.
    stage_budget = recovery.PlanarStageBudget(model, WINDOW, frac=1., t0=start)
    polish_info = {}
    def polish(planar, x, local):
        states["zero-seed"] = x
        t = perf_counter()
        local.deadline = min(local.deadline, t + POLISH_SECONDS)
        nscore, ngrad = model.scores, model.gradients
        lbfgsb(planar, x, local)
        polish_info.update(polish_alloc_s=local.deadline-t, polish_s=perf_counter()-t,
                           polish_scores=model.scores-nscore, polish_gradients=model.gradients-ngrad)

    nscore = model.scores
    zero = recovery.zero_stage(model, current, stage_budget, end-recovery.FINAL_RESERVE_S, polish=polish)
    zero.update(before=value, separate_scores=model.scores-nscore, **polish_info)
    stages.append(zero)
    retained, final = incumbent, incumbent_score
    candidate = stage_budget.best_x
    if candidate is not None:
        states["zero-best"] = candidate
        if param.violation(candidate) != 0:
            raise ValueError("Infeasible planar recovery")
        validated = lift.score_before(model.objective, candidate, end)
        if validated is None:
            report["validation"] = "deadline"
        elif validated[0] != stage_budget.best_f:
            raise ValueError("Polisher score differs from the official objective")
        else:
            report["validation"] = "passed"
            if validated[0] < final:
                retained, final = candidate, validated[0]
    else:
        report["validation"] = "no planar candidate"
    violation = param.violation(retained)
    elapsed = perf_counter() - start
    report.update(final_objective=final, violation=violation, elapsed_s=elapsed,
                  cpu_s=thread_time()-cpu_start, on_time=elapsed <= WINDOW,
                  separate_scores=model.scores, planar_gradients=model.gradients,
                  lifted_fused_evaluations=sum(s["evaluations"] for s in stages[:-1]))
    states["retained"] = retained
    return report, states
