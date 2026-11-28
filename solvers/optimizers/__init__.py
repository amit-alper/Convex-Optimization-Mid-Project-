"""Optimizers, one file per method. Each run_<method>(param, max_time, *, x0=None, record=None)
starts from x0 (default param.x0), honors max_time and returns a feasible n x q array.

pgd.py: projected gradient descent with an Armijo line search.
levenberg_marquardt.py: damped Gauss-Newton with Huber IRLS weights.
weighted_lm.py: LM with any IRLS weight rule (core/weights.py), sparse LU or preconditioned CG steps.
gnc.py: graduated non-convexity (Geman-McClure) around weighted_lm, to discount wrong distances.
bb_pgd.py: projected gradient with Barzilai-Borwein steps.
The last three also offer their points to a core.budget.Budget, which keeps the best one (gnc_v5.py).
Add a new method as a new file here and call it from an entry file in solvers/.
"""
