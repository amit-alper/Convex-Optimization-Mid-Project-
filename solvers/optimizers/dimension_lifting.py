"""Height curvature at a planar point and bounded optimization in 3D."""

from dataclasses import dataclass
from math import ceil
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, minimize
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

import problem


HEIGHT_LIMIT = 0.25
RETURN_RESERVE_S = 0.005
CURVATURE_CAP_S = 2.0
LIFT_SHARE = 0.65
MODE_COUNT = 3


class DeadlineReached(Exception):
    """Stop between sparse matrix products or optimizer evaluations."""


def score_before(objective, positions, deadline):
    """Return a score and its completion time if it finished before the cutoff."""
    if perf_counter() >= deadline:
        return None
    score = objective(positions)
    evaluated_at = perf_counter()
    return (score, evaluated_at) if evaluated_at < deadline else None


@dataclass
class HeightHessian:
    matrix: object
    coincident: int
    cusp_edges: np.ndarray


def grounded_height_hessian(model, x, *, edge_weights=None):
    """Build the grounded height Hessian, optionally weighting each edge coefficient."""
    param = model.param
    length = np.linalg.norm(model.incidence @ x, axis=1)
    slope = model.loss_slope(length - param.dist)
    coincident = length == 0
    coefficients = np.divide(slope, length, out=np.zeros_like(length), where=~coincident)
    # A zero target at zero distance has quadratic loss near the origin.
    coefficients[coincident & (param.dist == 0)] = 1.0
    cusp_edges = param.edges[coincident & (slope != 0)]
    if edge_weights is not None:
        weights = np.asarray(edge_weights, dtype=float)
        if weights.shape != coefficients.shape or not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError("Expected one finite positive height-curvature weight per edge")
        coefficients *= weights
    grounded = model.incidence[:, param.free].tocsr()
    weighted = grounded.multiply((coefficients / len(param.dist))[:, None]).tocsr()
    return HeightHessian((grounded.T @ weighted).tocsr(), int(coincident.sum()), cusp_edges)


def at_height(x, free, heights):
    lifted = np.column_stack((x, np.zeros(len(x))))
    lifted[free, 2] = heights
    return lifted


@dataclass
class Mode:
    eigenvalue: float
    rayleigh: float
    eigen_residual: float
    vector: np.ndarray
    probe_scale: float | None = None
    finite_difference: float | None = None
    verified: bool = False


def smallest_modes(hessian, deadline, count=MODE_COUNT):
    matrix = hessian.matrix
    n = matrix.shape[0]
    if n == 0:
        return [], "no free heights"

    def multiply(vector):
        if perf_counter() >= deadline:
            raise DeadlineReached
        product = matrix @ vector
        if perf_counter() >= deadline:
            raise DeadlineReached
        return product

    status = "converged"
    try:
        if perf_counter() >= deadline:
            raise DeadlineReached
        if n <= count:
            values, vectors = np.linalg.eigh(matrix.toarray())
        else:
            operator = LinearOperator(matrix.shape, matvec=multiply, dtype=float)
            values, vectors = eigsh(operator, k=count, which="SA", tol=1e-8, maxiter=500,
                                    v0=np.random.default_rng(0).standard_normal(n))
    except DeadlineReached:
        return [], "curvature deadline"
    except ArpackNoConvergence as error:
        values, vectors = error.eigenvalues, error.eigenvectors
        status = "partial convergence"

    modes = []
    for index in np.argsort(values):
        if perf_counter() >= deadline:
            return modes, "curvature deadline"
        eigenvalue, vector = float(values[index]), vectors[:, index]
        product = matrix @ vector
        rayleigh = float((vector @ product) / (vector @ vector))
        residual = float(np.linalg.norm(product - eigenvalue * vector))
        if perf_counter() >= deadline:
            return modes, "curvature deadline"
        modes.append(Mode(eigenvalue, rayleigh, residual, vector))
    return modes, status


def verify_modes(param, x, start_score, hessian, modes, deadline):
    for mode in modes:
        if perf_counter() >= deadline:
            break
        full = np.zeros(param.n)
        full[param.free] = mode.vector
        # The smooth Hessian omits cusps. A probe along such an edge cannot verify it.
        if np.any(np.abs(full[hessian.cusp_edges[:, 0]] - full[hessian.cusp_edges[:, 1]]) > 1e-12):
            continue
        scale = np.max(np.abs(full))
        best_error = np.inf
        for peak in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5):
            if perf_counter() >= deadline:
                break
            step = peak / scale
            plus = score_before(param.objective, at_height(x, param.free, step * mode.vector), deadline)
            if plus is None:
                break
            minus = score_before(param.objective, at_height(x, param.free, -step * mode.vector), deadline)
            if minus is None:
                break
            difference = (plus[0] - start_score) + (minus[0] - start_score)
            finite_difference = difference / (step**2 * (mode.vector @ mode.vector))
            error = abs(finite_difference - mode.rayleigh)
            if error < best_error:
                best_error = error
                mode.probe_scale = step
                mode.finite_difference = finite_difference
        mode.verified = (mode.rayleigh < -1e-12 and mode.finite_difference is not None
                         and mode.finite_difference < 0 and best_error <= 0.10 * abs(mode.rayleigh))


def seed_peak(param):
    return min(0.01, 0.2 * float(np.median(param.dist)))


def unit_peak_direction(vector):
    return vector / vector[np.argmax(np.abs(vector))]


def seed_height(param, x, mode, start_score, deadline):
    direction = unit_peak_direction(mode.vector)
    peak = seed_peak(param)
    for _ in range(16):
        if perf_counter() >= deadline:
            break
        positions = at_height(x, param.free, peak * direction)
        scored = score_before(param.objective, positions, deadline)
        if scored is None:
            break
        if scored[0] < start_score:
            return positions, scored[0]
        peak *= 0.5
    return None, None


class LiftedObjective:
    def __init__(self, model, *, height_limit=HEIGHT_LIMIT):
        self.model = model
        self.param = model.param
        self.template = np.zeros((self.param.n, 3))
        self.template[self.param.anchor, :2] = self.param.anchor_pos
        count = len(self.param.free)
        self.bounds = Bounds(np.tile([0., 0., -height_limit], count), np.tile([1., 1., height_limit], count))

    def vector(self, positions):
        return positions[self.param.free].ravel()

    def positions(self, vector):
        positions = self.template.copy()
        positions[self.param.free] = vector.reshape(-1, 3)
        return positions

    def value_gradient(self, positions):
        model = self.model
        differences = model.incidence @ positions
        lengths = np.linalg.norm(differences, axis=1)
        r = lengths - self.param.dist
        loss = problem.huber(r, self.param.delta) if model.huber else 0.5 * r * r
        value = float(np.mean(loss))
        slope = model.loss_slope(r)
        coefficients = np.divide(slope, lengths, out=np.zeros_like(lengths), where=lengths > 0)
        gradient = model.incidence.T @ (coefficients[:, None] * differences / len(r))
        return value, self.vector(gradient)


def optimize_lifted(model, seed, seed_value, deadline, *, height_limit=HEIGHT_LIMIT, minimizer=None, record=None):
    """Optimize from a feasible seed already scored before the cutoff."""
    if record is not None:
        record(seed)
    if perf_counter() + RETURN_RESERVE_S >= deadline:
        return seed, seed_value, 0, "lifting deadline"
    lifted = LiftedObjective(model, height_limit=height_limit)
    best, best_value = seed, seed_value
    longest = 0.0
    evaluations = 0

    def evaluate(vector):
        nonlocal best, best_value, longest, evaluations
        started = perf_counter()
        if started + longest + RETURN_RESERVE_S >= deadline:
            raise DeadlineReached
        positions = lifted.positions(vector)
        if perf_counter() >= deadline:
            raise DeadlineReached
        value, gradient = lifted.value_gradient(positions)
        evaluated_at = perf_counter()
        evaluations += 1
        if evaluated_at >= deadline:
            raise DeadlineReached
        longest = max(longest, evaluated_at - started)
        if value < best_value and np.isfinite(value) and np.all((vector >= lifted.bounds.lb) & (vector <= lifted.bounds.ub)):
            best, best_value = positions, value
        return value, gradient

    objective = evaluate
    if record is not None:
        next_snapshot = 1

        def objective(vector):
            nonlocal next_snapshot
            result = evaluate(vector)
            if evaluations == next_snapshot:
                record(best)
                next_snapshot = max(evaluations + 1, ceil(1.25 * evaluations))
            return result

    minimize_run = minimize if minimizer is None else minimizer
    try:
        result = minimize_run(objective, lifted.vector(seed), method="L-BFGS-B", jac=True, bounds=lifted.bounds,
                              options={"ftol": np.finfo(float).eps, "gtol": 1e-10, "maxiter": 10**9, "maxfun": 10**9})
        status = str(result.message)
    except DeadlineReached:
        status = "lifting deadline"
    if record is not None:
        record(best)
    return best, best_value, evaluations, status


def prepare_lift(model, x, start_score, deadline, summary, *, optimize=None,
                 curvature_cap_s=CURVATURE_CAP_S, lift_share=LIFT_SHARE, snapshot=None,
                 mode_count=MODE_COUNT, propose_seed=None):
    """Probe curvature, then seed and optimize the lift on the remaining clock.

    A seed proposer receives the original Hessian and screened modes. It can supply
    a seed, its course score validated by the curvature deadline, and its source.
    """
    param = model.param
    started = perf_counter()
    curvature_deadline = min(started + curvature_cap_s, deadline)
    if started >= curvature_deadline:
        summary.update(curvature_stop="curvature deadline", lift_stop="work deadline")
        return [], None
    hessian = grounded_height_hessian(model, x)
    modes, status = smallest_modes(hessian, curvature_deadline, count=mode_count)
    verify_modes(param, x, start_score, hessian, modes, curvature_deadline)
    proposal = None
    if propose_seed is not None:
        proposal = propose_seed(model, x, start_score, hessian, modes, curvature_deadline, summary)
    summary.update(curvature_s=perf_counter() - started, curvature_stop=status,
                   coincident=hessian.coincident, cusp_edges=len(hessian.cusp_edges),
                   verified_modes=sum(mode.verified for mode in modes))
    mode = next((mode for mode in modes if mode.verified), None)
    if mode is None and proposal is None:
        summary["lift_stop"] = "no verified negative mode"
        return modes, None

    started = perf_counter()
    if started >= deadline:
        summary["lift_stop"] = "work deadline"
        return modes, None
    lift_deadline = started + lift_share * (deadline - started)
    if proposal is None:
        seed, seed_score = seed_height(param, x, mode, start_score, lift_deadline)
        source = "original"
    else:
        seed, seed_score, source = proposal
    summary["lift_seed_objective"] = seed_score
    if seed is None:
        summary.update(lift_s=perf_counter() - started, lift_stop="no downhill finite seed")
        return modes, None
    if propose_seed is not None:
        summary["seed_source"] = source
    optimize = optimize_lifted if optimize is None else optimize
    if snapshot is not None:
        lifted, value, evaluations, stop = optimize(model, seed, seed_score, lift_deadline,
                                                    record=lambda x: snapshot(x, "Bounded 3D lift"))
    else:
        lifted, value, evaluations, stop = optimize(model, seed, seed_score, lift_deadline)
    summary.update(lift_s=perf_counter() - started, lift_objective=value, lift_stop=stop,
                   lift_evaluations=evaluations, seed_peak_height=float(np.max(np.abs(seed[:, 2]))),
                   peak_height=float(np.max(np.abs(lifted[:, 2]))),
                   rms_height=float(np.sqrt(np.mean(lifted[param.free, 2] ** 2))))
    return modes, lifted
