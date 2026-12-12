"""Presentation figures for the typical failure of each course baseline, one PNG per state.

baseline-mds-u-shape/       MDS + PGD on C_1 (a U around a hole)
  1-good-layout.png         the final solver's layout: the U the data describe
  2-shortest-path.png       across the hole, the shortest path runs around the U and is much
                            longer than the straight line between its two ends
  3-mds-start.png           MDS-MAP uses that path length as the straight distance, so it pushes
                            the arms apart and squashes the U
  4-mds-pgd.png             PGD only takes local steps and keeps the squashed U

baseline-lm-local-minimum/  LM from the random x0 on A_1
  1-random-start.png        almost every distance is violated
  2-lm.png                  LM stops in a fold (a local minimum): many distances stay violated
  3-mds-pgd.png             the same data with a better start: every distance fits
  4-final.png               the final solver on the same data

Each solver runs through the course runner (separate process, official budget), as in
visualization/visualize.py. Results are cached in results/presentation-cache/, so a second run
only redraws. Pass --rerun to solve again. Run from the repository root:

    python -B -m presentation_visualizations.baseline_failures
    python -B -m presentation_visualizations.baseline_failures --run long --rerun
"""

import argparse
import json
import sys

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from pipelines.paths import COURSE, RESULTS, SOLVERS
from visualization.problem_definition import (
    ANCHOR, ANCHOR_COLOR, BAD_COLOR, CMAP, FIT_COLOR, OUTPUT, SENSOR_COLOR, TEXT_SIZE,
    setup_axis, style_colorbar,
)

sys.path.insert(0, str(COURSE))    # course `problem` and `common.runner`
sys.path.insert(0, str(SOLVERS))   # `initialization.mds` for the MDS-MAP start alone
import problem  # noqa: E402
from common.runner import run, value  # noqa: E402
from initialization.mds import mds_map  # noqa: E402

CACHE = RESULTS / "presentation-cache"
MDS_PGD = SOLVERS / "mds_pgd.py"
LM = SOLVERS / "levenberg_marquardt.py"
REFERENCE = SOLVERS / "gnc_v5_lbfgsb_combined_lifting.py"   # the final solver
PATH_COLOR = "#7b3fa0"
ARMS = colormaps["coolwarm"]
# A_1 has no wrong distances: its good layout fits every edge to within 0.005, so a fold's
# residuals are small in absolute terms. Same colors as problem_definition, finer scale.
A_FITS = 0.01
A_NORM = Normalize(vmin=0, vmax=0.05)

ANCHOR_HANDLE = Line2D([], [], ls="", marker="D", ms=8, color=ANCHOR_COLOR, label=ANCHOR[0])
ARM_HANDLE = Line2D([], [], ls="", marker="o", ms=7, color=ARMS(0.1),
                    label="sensor (color = x in the good layout)")
PATH_HANDLE = Line2D([], [], c=PATH_COLOR, lw=2.6, label="shortest path through measured edges")
TIPS_HANDLE = Line2D([], [], ls="", marker="o", ms=9, mfc="white", mec=PATH_COLOR, mew=2,
                     label="the two tip sensors")


# ---------------------------------------------------------------- data

def load(instance):
    return problem.load(COURSE / "public" / instance)


def solve(param, instance, solver, budget, rerun=False):
    """Projected positions and official objective of one course-runner trial (cached)."""
    cache = CACHE / f"{instance.removesuffix('.npz')}-{solver.stem}-{budget:g}s.npz"
    if cache.exists() and not rerun:
        saved = np.load(cache)
        return saved["x"], float(saved["objective"])
    print(f"running {solver.name} on {instance} ({budget:g} s) ...")
    result = run(solver, "problem", COURSE / "public" / instance, budget, root=COURSE)
    objective = value(problem, param, result)
    if objective is None:
        raise SystemExit(f"{solver.name} on {instance}: status {result['status']}\n{result['error']}")
    x = problem.project(result["x"], param)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(cache, x=x, objective=objective)
    return x, objective


def shortest_path(param, source, target):
    """Node sequence and length of the shortest path through the measured edges."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra

    first, second = param.edges.T
    graph = sp.csr_matrix((param.dist, (first, second)), shape=(param.n, param.n))
    lengths, previous = dijkstra(graph, directed=False, indices=source, return_predecessors=True)
    path = [target]
    while path[-1] != source:
        path.append(previous[path[-1]])
    return np.array(path[::-1]), float(lengths[target])


def nearest_free(param, x, point):
    return param.free[np.argmin(np.linalg.norm(x[param.free] - point, axis=1))]


# ---------------------------------------------------------------- drawing

# Fixed layout in inches, the same for every image in a folder, so the plot never moves or
# rescales between slides: title strip on top, a 4.8-inch square plot, then one line of note
# and room for up to three legend rows below.
PLOT, LEFT, PLOT_BOTTOM, LEGEND_TOP, HEIGHT = 4.8, 0.7, 1.8, 1.25, 7.1


def panel(title, width=6.2, left=LEFT):
    figure = Figure(figsize=(width, HEIGHT))
    FigureCanvasAgg(figure)
    axis = figure.add_axes([left / width, PLOT_BOTTOM / HEIGHT, PLOT / width, PLOT / HEIGHT])
    setup_axis(axis, title)
    return figure, axis


def save(figure, folder, name, handles=None):
    if handles:
        figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, LEGEND_TOP / HEIGHT),
                      ncols=1, frameon=False, fontsize=TEXT_SIZE)
    path = OUTPUT / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)   # fixed canvas, no tight crop: same pixel size in a folder
    print(f"PNG written to {path}")


def draw_nodes(axis, param, x, colors=SENSOR_COLOR, size=6):
    axis.scatter(*x[param.free].T, s=size, c=colors, linewidths=0, zorder=2)
    axis.scatter(*x[param.anchor].T, s=70, marker="D", c=ANCHOR_COLOR, edgecolors="white",
                 linewidths=0.8, zorder=4)


def draw_residual_edges(axis, param, x, norm, fits, width=0.9):
    """Edges colored like problem_definition: green fits, orange violated. Returns #violated."""
    residuals = np.abs(param.residuals(x))
    order = np.argsort(residuals)   # violated edges on top
    axis.add_collection(LineCollection(x[param.edges[order]], array=residuals[order], cmap=CMAP,
                                       norm=norm, linewidths=width, zorder=1))
    return int((residuals > fits).sum())


def residual_colorbar(figure, axis, norm, fits):
    box = axis.get_position()   # thin bar right of the plot, 70% of its height
    cax = figure.add_axes([box.x1 + 0.3 / figure.get_figwidth(), box.y0 + 0.15 * box.height,
                           0.15 / figure.get_figwidth(), 0.7 * box.height])
    bar = figure.colorbar(ScalarMappable(norm=norm, cmap=CMAP), cax=cax, extend="max")
    style_colorbar(bar)
    top = norm.vmax
    bar.set_ticks([0, fits, top / 2, top],
                  labels=["0", f"{fits:g}", f"{top / 2:g}", rf"$\geq${top:g}"])


def mark_pair(axis, x, pair, style):
    axis.plot(*x[list(pair)].T, **style, zorder=5)
    axis.scatter(*x[list(pair)].T, s=90, facecolors="white", edgecolors=PATH_COLOR, linewidths=2,
                 zorder=6)


def note(axis, text, color="0.15"):
    """One line under the plot, so it never covers nodes."""
    axis.set_xlabel(text, fontsize=TEXT_SIZE, color=color, labelpad=8)


# ---------------------------------------------------------------- figures

def mds_u_shape_figures(budget, rerun):
    """C_1: why MDS-MAP squashes a U, and that PGD cannot undo it."""
    folder, instance = "baseline-mds-u-shape", "C_1.npz"
    param = load(instance)
    reference, reference_value = solve(param, instance, REFERENCE, budget, rerun)
    start = problem.project(mds_map(param), param)
    pgd, pgd_value = solve(param, instance, MDS_PGD, budget, rerun)

    # Two sensors at the tips of the U arms (found on the reference layout).
    tips = (nearest_free(param, reference, (0.08, 0.92)), nearest_free(param, reference, (0.92, 0.92)))
    path, path_length = shortest_path(param, *tips)
    straight = float(np.linalg.norm(reference[tips[0]] - reference[tips[1]]))
    in_mds = float(np.linalg.norm(start[tips[0]] - start[tips[1]]))
    in_pgd = float(np.linalg.norm(pgd[tips[0]] - pgd[tips[1]]))
    # Color every sensor by its x in the reference layout: left arm blue, right arm red.
    colors = ARMS(reference[param.free, 0])

    figure, axis = panel("Final solver")
    draw_nodes(axis, param, reference, colors)
    note(axis, f"objective {reference_value:.2e}")
    save(figure, folder, "1-good-layout.png", [ARM_HANDLE, ANCHOR_HANDLE])

    figure, axis = panel("Shortest path goes around")
    draw_nodes(axis, param, reference, colors)
    axis.plot(*reference[path].T, c=PATH_COLOR, lw=2.6, zorder=5)
    mark_pair(axis, reference, tips, dict(ls="none"))   # tip markers only, no straight line
    note(axis, f"path {path_length:.2f} vs straight {straight:.2f} "
               f"(+{100 * (path_length / straight - 1):.0f}%)", color=PATH_COLOR)
    save(figure, folder, "2-shortest-path.png", [PATH_HANDLE, TIPS_HANDLE, ANCHOR_HANDLE])

    figure, axis = panel("MDS-MAP start")
    draw_nodes(axis, param, start, colors)
    mark_pair(axis, start, tips, dict(ls="--", lw=2, c=PATH_COLOR))
    note(axis, f"tips {in_mds:.2f} apart (truth {straight:.2f})", color=PATH_COLOR)
    save(figure, folder, "3-mds-start.png", [ARM_HANDLE, ANCHOR_HANDLE, TIPS_HANDLE])

    worse = 100 * (pgd_value / reference_value - 1)
    figure, axis = panel("MDS + PGD")
    draw_nodes(axis, param, pgd, colors)
    note(axis, f"{worse:+.0f}% vs final solver", color=BAD_COLOR)
    save(figure, folder, "4-mds-pgd.png", [ARM_HANDLE, ANCHOR_HANDLE])

    # The other baseline on the same network, for comparison.
    lm, lm_value = solve(param, instance, LM, budget, rerun)
    worse = 100 * (lm_value / reference_value - 1)
    figure, axis = panel("LM")
    draw_nodes(axis, param, lm, colors)
    note(axis, f"{worse:+.0f}% vs final solver", color=BAD_COLOR)
    save(figure, folder, "5-lm.png", [ARM_HANDLE, ANCHOR_HANDLE])
    print(f"C_1 objectives: final {reference_value:.4e}, MDS + PGD {pgd_value:.4e}, LM {lm_value:.4e}")
    print(f"C_1 tips: straight {straight:.3f}, path {path_length:.3f}, "
          f"MDS {in_mds:.3f}, MDS + PGD {in_pgd:.3f}")


def lm_local_minimum_figures(budget, rerun):
    """A_1: LM from the random start stays folded; the same data fit almost perfectly."""
    folder, instance = "baseline-lm-local-minimum", "A_1.npz"
    param = load(instance)
    start = problem.project(param.x0, param)
    lm, lm_value = solve(param, instance, LM, budget, rerun)
    good, good_value = solve(param, instance, MDS_PGD, budget, rerun)
    final, final_value = solve(param, instance, REFERENCE, budget, rerun)

    m = len(param.edges)
    states = (
        ("1-random-start.png", start, param.objective(start), "Random start"),
        ("2-lm.png", lm, lm_value,
         "LM: stuck in a fold"),
        ("3-mds-pgd.png", good, good_value, "MDS + PGD"),
        ("4-final.png", final, final_value, "Final solver"),
    )
    for name, x, objective, title in states:
        figure, axis = panel(title, width=6.8, left=0.35)
        bad = draw_residual_edges(axis, param, x, A_NORM, A_FITS)
        draw_nodes(axis, param, x, size=40)
        color = BAD_COLOR if bad > 0.05 * m else FIT_COLOR
        note(axis, f"{bad} of {m} distances violated",
             color=color)
        residual_colorbar(figure, axis, A_NORM, A_FITS)
        save(figure, folder, name, [Line2D([], [], ls="", marker="o", ms=7, color=SENSOR_COLOR,
                                           label=r"sensor $x_i$"), ANCHOR_HANDLE])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", choices=("short", "long"), default="short",
                        help="course time limit (default: short)")
    parser.add_argument("--rerun", action="store_true", help="ignore cached solver results")
    args = parser.parse_args()
    budget = json.loads((COURSE / "package.json").read_text(encoding="utf-8"))["runs"][args.run]
    mds_u_shape_figures(budget, args.rerun)
    lm_local_minimum_figures(budget, args.rerun)


if __name__ == "__main__":
    main()
