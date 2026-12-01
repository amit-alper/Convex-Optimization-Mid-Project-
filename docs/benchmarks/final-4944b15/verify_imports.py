"""Verify imports before timing, following the course child's import order."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

from pipelines.paths import COURSE

mode, *args = sys.argv[1:]
course = Path(args[0]).resolve()
if mode == "course":
    from itertools import product

    sys.path.insert(0, str(course))
    import problem

    assert Path(problem.__file__).resolve() == course / "problem.py"
    limits = json.loads((course / "package.json").read_text())["runs"]
    assert limits == {"short": 5.0, "long": 20.0}
    names = [f"{family}_{number}.npz" for family, number in product("ABCD", range(1, 4))]
    assert sorted(p.name for p in (course / "public").glob("*.npz")) == names
    for name in names:
        param = problem.load(course / "public" / name)
        assert param.x0.shape == (param.n, param.q)
    assert (course / "common" / "runner.py").is_file()
    files = {str(path.relative_to(course)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(course.rglob("*")) if path.is_file()}
    print(json.dumps({"budgets_s": limits, "public_instances": names, "sha256": files}, indent=2))
elif mode == "imports":
    import numpy

    solver_file, intended_tree, other_tree, arm = args[1:]
    solver_file, intended_tree, other_tree = map(lambda p: Path(p).resolve(),
                                                (solver_file, intended_tree, other_tree))
    assert course == COURSE.resolve()
    assert solver_file.parent == intended_tree / "solvers"
    assert os.sched_getaffinity(0) == {int(os.environ["POLISH_CPU"])}
    sys.path.insert(0, str(course))
    from common.instances import to_numpy
    import common.runner
    import problem

    spec = importlib.util.spec_from_file_location("student_solver", solver_file)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(solver_file.parent))
    spec.loader.exec_module(module)
    assert callable(module.solver)

    local = {"student_solver": str(solver_file)}
    for name, loaded in sorted(sys.modules.items()):
        origin = getattr(loaded, "__file__", None)
        if not origin:
            continue
        path = Path(origin).resolve()
        if path.is_relative_to(course):
            local[name] = str(path)
        elif any(path.is_relative_to(tree / "solvers") for tree in (intended_tree, other_tree)):
            assert path.is_relative_to(intended_tree / "solvers"), (arm, name, path)
            local[name] = str(path)
        elif name.split(".")[0] in {"core", "initialization", "optimizers"} or name.startswith("gnc_v5"):
            raise AssertionError((arm, name, path))

    package_checks = {
        "mds_pgd": {"initialization.mds", "optimizers.pgd"},
        "lm": {"optimizers.levenberg_marquardt"},
        "gnc_v5": {"core.pipeline", "core.budget", "optimizers.gnc", "optimizers.weighted_lm",
                   "initialization.hop_mds", "initialization.rubber_band"},
        "lbfgsb": {"gnc_v5", "core.pipeline", "optimizers.weighted_lm", "optimizers.lbfgsb"},
        "combined": {"gnc_v5", "core.pipeline", "core.budget", "optimizers.weighted_lm",
                     "optimizers.lbfgsb", "optimizers.dimension_lifting", "optimizers.height_recovery"},
    }
    assert package_checks[arm] <= local.keys(), (arm, package_checks[arm] - local.keys())
    assert Path(problem.__file__).resolve() == course / "problem.py"
    assert Path(common.runner.__file__).resolve() == course / "common" / "runner.py"

    print(json.dumps({
        "arm": arm, "solver": str(solver_file), "intended_solver_tree": str(intended_tree),
        "sys_path": sys.path, "local_module_origins": local,
        "local_module_sha256": {name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                for name, path in local.items()},
    }, indent=2))
else:
    raise SystemExit(f"unknown check {mode}")
