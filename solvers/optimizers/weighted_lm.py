"""Weighted Levenberg-Marquardt with box constraints, the workhorse of gnc_v5.

Each iteration, at the current point:
    r, J  = residuals and Jacobian (core.derivatives.Model),   w = weight_rule(r) (core/weights.py)
    solve (J^T W J + lam * diag(J^T W J)) dz = -J^T W r
    try z + dz, projected onto the box; accept if the weighted cost (1/2) sum w r^2 (w fixed) decreases.

With the graded loss's IRLS rule this minimizes the graded objective (for Huber, IRLS); with a GNC rule
it is the inner solver of GNC (optimizers/gnc.py). Accepted points are offered to the budget
(core/budget.py), which keeps the best one.

Linear solves (`linear`):
  "direct"  sparse LU (SuperLU), exact; about 20 ms per solve on the 1500-2500 node instances.
  "cg"      preconditioned conjugate gradients, inexact: a 2x2 block-Jacobi preconditioner (one block per
            node), warm-started from the previous step, stopped at a loose relative tolerance. An inexact
            step is fine for LM, since every step is checked by the decrease test anyway.

The baseline optimizers/levenberg_marquardt.py is the plain, unweighted version with exact solves.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from problem import project
from core.budget import Budget
from core.derivatives import Model
from core.weights import w_for_loss


def solve_direct(A, diag, lam, g, x0=None):
    M = A + sp.diags(lam * diag)
    try:
        return spla.spsolve(M.tocsc(), -g)
    except Exception:                                   # singular: fall back to CG
        return spla.cg(M, -g, maxiter=200)[0]


def block_jacobi(A, diag, lam):
    """Inverse of the 2x2 diagonal blocks of A + lam * diag(diag), as a LinearOperator (q = 2)."""
    a = A.diagonal() + lam * diag
    a11, a22 = a[0::2], a[1::2]
    a12 = A.diagonal(1)[0::2]
    det = a11 * a22 - a12 * a12
    det = np.where(np.abs(det) > 1e-300, det, 1e-300)
    i11, i22, i12 = a22 / det, a11 / det, -a12 / det

    def apply(v):
        v1, v2 = v[0::2], v[1::2]
        out = np.empty_like(v)
        out[0::2] = i11 * v1 + i12 * v2
        out[1::2] = i12 * v1 + i22 * v2
        return out

    return spla.LinearOperator(A.shape, matvec=apply, dtype=float)


def solve_cg(A, diag, lam, g, x0=None, rtol=1e-2, maxiter=40):
    shift = lam * diag
    op = spla.LinearOperator(A.shape, matvec=lambda v: A @ v + shift * v, dtype=float)
    dz, _ = spla.cg(op, -g, x0=x0, rtol=rtol, maxiter=maxiter, M=block_jacobi(A, diag, lam))
    return dz


LINEAR_SOLVERS = {"direct": solve_direct, "cg": solve_cg}


def weighted_lm(model, x, weight_rule, budget, max_iters=100, lam=1e-3, rtol=1e-9, tag="lm", offer=True,
                linear="direct"):
    """Run LM until max_iters, the budget expires, or 3 iterations in a row decrease the weighted cost by
    less than rtol (relative). Returns the last accepted point (projected)."""
    solve = LINEAR_SOLVERS[linear]
    param = model.param
    x = project(x, param)
    z = model.to_vector(x)
    small, dz = 0, None
    for _ in range(max_iters):
        if budget.expired():
            break
        r = model.residuals(x)
        if budget.expired():
            break
        J = model.jacobian(x)
        if budget.expired():
            break
        w = weight_rule(r)
        if budget.expired():
            break
        cost = 0.5 * float(w @ (r * r))
        if budget.expired():
            break
        weight_matrix = sp.diags(w)
        if budget.expired():
            break
        JW = weight_matrix @ J
        del weight_matrix
        if budget.expired():
            break
        A = J.T @ JW
        if budget.expired():
            break
        A = A.tocsr()
        if budget.expired():
            break
        g = JW.T @ r
        if budget.expired():
            break
        diag = np.maximum(A.diagonal(), 1e-12)
        while not budget.expired():
            dz = solve(A, diag, lam, g, x0=dz)
            if budget.expired():
                return x
            if not np.all(np.isfinite(dz)):
                dz = None
                lam *= 4.0
                continue
            x_new = project(model.to_positions(z + dz, x), param)
            if budget.expired():
                return x
            r_new = model.residuals(x_new)
            cost_new = 0.5 * float(w @ (r_new * r_new))
            if budget.expired():
                return x
            if np.isfinite(cost_new) and cost_new < cost:
                lam = max(lam / 3.0, 1e-12)
                break
            lam *= 4.0
            if lam > 1e12:
                return x
        else:
            break
        # Commit the iterate only if its required graded score made the cutoff.
        if offer and budget.offer(x_new, tag) == np.inf:
            return x
        decrease = (cost - cost_new) / max(cost, 1e-300)
        x, z = x_new, model.to_vector(x_new)
        small = small + 1 if decrease < rtol else 0
        if small >= 3:
            break
    return x


def run_weighted_lm(param, max_time, *, x0=None, record=None, linear="cg"):
    """The team's optimizer convention: LM with the graded loss's IRLS weights from x0 (default param.x0).
    Returns the best projected point within 0.85 max_time."""
    model = Model(param)
    budget = Budget(model, max_time, record=record)
    x = project(param.x0 if x0 is None else x0, param)
    budget.offer(x, "start")
    weighted_lm(model, x, w_for_loss(param.loss, param.delta), budget, max_iters=10**9, linear=linear)
    result = x if budget.best_x is None else budget.best_x
    budget.record_final(result)
    return result
