"""Record the PGD trace for existing scripts that use this command."""

from experiments.pipelines.paths import SOLVERS
from experiments.pipelines.record_trace import main


if __name__ == "__main__":
    main(SOLVERS / "baselines/pgd.py", render=False)
