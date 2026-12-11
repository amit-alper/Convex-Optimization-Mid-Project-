"""Starting points for standalone solvers and budget-based recipes.

baseline_initialization.py: x0, random, collapsed center, classical MDS (the course baseline start).
mds.py: the MDS-MAP steps behind mds_start.
hop_mds.py: MDS-MAP on hop counts with landmarks (robust to wrong distances; gnc_v5 on collinear anchors).
rubber_band.py: anchored harmonic embedding, then spread (gnc_v5 on the other Huber instances).
noisy_harmonic.py: the rubber band with random log-normal spring weights (experiment 11).
trusted_mds.py: MDS-MAP with shortest paths over d / trust.
trusted_starts.py: trusted starts in the GNC pipeline's start(model, budget) protocol, and best_of_starts.

Standalone entry files expose initialize(param, max_time) and charge its runtime to the solver budget.
Recipe starts receive (model, budget). Both interfaces return a projected n x q array.
"""
