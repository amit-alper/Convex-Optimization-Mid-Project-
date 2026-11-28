"""Starting points, one file per family. Each function takes param and returns a projected n x q array.

baseline_initialization.py: x0, random, collapsed center, classical MDS (the course baseline start).
mds.py: the MDS-MAP steps behind mds_start.
hop_mds.py: MDS-MAP on hop counts with landmarks (robust to wrong distances; gnc_v5 on collinear anchors).
rubber_band.py: anchored harmonic embedding, then spread (gnc_v5 on the other Huber instances).
Add new strategies as new files here. An entry file in solvers/ wraps one of them in
initialize(param, max_time) and subtracts the time it actually took from the optimizer's budget.
"""
