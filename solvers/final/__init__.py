"""The submitted solver and the stages it is built from.

combined_solver.py: the submitted solver (root solver.py imports it): picks the lifting policy per budget.
gnc_pipeline.py: robust start -> LM warm-up -> GNC -> LM -> BB-PGD polish (originally gnc_v5).
lbfgsb_polish.py: gnc_pipeline with L-BFGS-B as the final polish (originally gnc_v5_lbfgsb).
lifting.py: escape a planar local minimum by lifting into 3D, then recover the plane.
short_lifting.py: the 5 s policy: a short lift within the budget.
repeated_lifting.py: the 20 s policy: a second lift when time remains.
"""
