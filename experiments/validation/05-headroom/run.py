"""05 Headroom: with unlimited time, how much lower can the objective go, and does it come from depth or breadth?

Nothing graded changes. Parts (run in this order; depth reuses breadth's best point):
  breadth   4 start/warm-up variants x 5 seeds of the reviewed combined solver at 20 s each
  depth     one 300 s run lifting until 3 lifts in a row fail, alone and from breadth's best point

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B experiments/validation/05-headroom/run.py   # about 25 minutes
    python -B experiments/validation/05-headroom/run.py --only depth --instances C_1 --budget 120
    python -B experiments/validation/05-headroom/run.py --plot-only
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.common import run_parts  # noqa: E402

if __name__ == "__main__":
    run_parts(__file__, ["breadth", "depth"])
