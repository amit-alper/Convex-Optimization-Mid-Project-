"""06 Speed at 5 s: would a faster solver pay off on the 5 s budget?

Nothing graded changes. Three parts:
  speedup    the reviewed 5 s solver with every time setting x N (default N = 1, 1.25, 1.5, 2, 4), 5 repeats,
             on B, C, D _1 to _3; compared with the reviewed 20 s solver from experiment 05
  speedup20  the same emulation for the reviewed 20 s solver (N = 0.5, 0.75, 1, 1.5, 2), 3 repeats
  course     the reviewed solver through the course runner at 5 s and 20 s, and 20 probes of C_3

    experiments\\06-speed-at-5s\\confirmation.cmd    # all parts as recorded, about 90 minutes, quiet machine
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/speed/06-speed-at-5s/run.py --only speedup
    python -B experiments/speed/06-speed-at-5s/run.py --plot-only"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import run_parts  # noqa: E402

if __name__ == "__main__":
    run_parts(__file__, ["speedup", "speedup20", "course"])
