"""Save four presentation figures that explain the localization problem.

1. problem-definition.png  The input: anchors, sensors and measured distances.
2. problem-output.png      The output: a position x_i for every sensor.
   problem-legend.png      One shared legend row for 1 and 2 shown side by side.
3. why-its-hard.png        A random start: almost every distance is violated.
4. huber-vs-squared.png    The two losses rho(t) side by side.

The figures use a small synthetic network with a fixed seed, so every run gives the
same pictures. Run from the repository root:

    python -m visualization.problem_definition
"""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from pipelines.paths import ROOT

OUTPUT = ROOT / "presentation_visualizations"
SEED = 7
SENSOR_COLOR = "#284869"
ANCHOR_COLOR = "#ca4636"
EDGE_COLOR = "#3f8fd2"       # measured pair
SENSOR_FILL = "#c7e0f7"      # unknown sensor: light fill, navy ring
# Toy-network panels: rounded card with a soft top-to-bottom gradient, halos behind nodes.
PANEL_TOP, PANEL_BOTTOM, PANEL_EDGE = "#f7fafe", "#e3edf8", "#c9d8ea"
SENSOR_HALO, ANCHOR_HALO = "#8fc1ec", "#f0a395"
FIT_COLOR = "#2e8b57"
BAD_COLOR = "#e08a1e"
FITS = 0.05  # an edge "fits" when its residual is below this
# Residual colors: green (fits) -> yellow -> orange (violated), capped at 0.3.
CMAP = LinearSegmentedColormap.from_list("fit", [FIT_COLOR, "#e9c46a", BAD_COLOR])
NORM = Normalize(vmin=0, vmax=0.3)
# Font sizes, large enough to read on a slide.
TITLE_SIZE = 22
TEXT_SIZE = 17
TICK_SIZE = 15
COLORBAR = dict(shrink=0.7, aspect=25, pad=0.02)  # thin bar close to the plot


def toy_network(seed=SEED):
    """Nine sensors on a jittered grid, four anchors, edges between near neighbors."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.18, 0.82, 3)
    sensors = np.array([(x, y) for x in grid for y in grid]) + rng.uniform(-0.06, 0.06, (9, 2))
    anchors = np.array([[0.04, 0.42], [0.60, 0.04], [0.96, 0.58], [0.40, 0.96]])
    positions = np.vstack([anchors, sensors]).clip(0, 1)
    anchor = np.arange(len(anchors))

    n = len(positions)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if j >= len(anchors)]
    lengths = np.array([np.linalg.norm(positions[i] - positions[j]) for i, j in pairs])
    edges = np.array([p for p, d in zip(pairs, lengths) if d < 0.38])
    true = np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1)
    dist = true * (1 + 0.01 * rng.standard_normal(len(true)))  # 1% noise

    # One wrong distance: a sensor-sensor edge measured far too long.
    candidates = [k for k, (i, j) in enumerate(edges) if i >= len(anchors) and true[k] > 0.25]
    wrong = candidates[0]
    dist[wrong] = true[wrong] + 0.35

    x0 = rng.uniform(0, 1, positions.shape)
    x0[anchor] = anchors
    return dict(positions=positions, anchor=anchor, edges=edges, dist=dist, wrong=wrong, x0=x0)


def residuals(net, x):
    lengths = np.linalg.norm(x[net["edges"][:, 0]] - x[net["edges"][:, 1]], axis=1)
    return np.abs(lengths - net["dist"])


def objective(net, x, delta=FITS):
    """The problem's objective: mean Huber loss of the residuals."""
    r = residuals(net, x)
    return float(np.mean(np.where(r <= delta, r * r / 2, delta * r - delta * delta / 2)))


def show_objective(axis, net, x):
    axis.set_xlabel(rf"objective $f(x^0) = {objective(net, x):.4f}$", fontsize=TEXT_SIZE, labelpad=8)


def setup_axis(axis, title, tinted=False):
    axis.set_title(title, fontsize=TITLE_SIZE, fontweight="semibold", color="#1b2a3a")
    axis.set(xlim=(-0.04, 1.04), ylim=(-0.04, 1.04), xticks=[], yticks=[])
    axis.set_aspect("equal")
    if tinted:   # rounded gradient card, no frame
        axis.spines[:].set_visible(False)
        card = FancyBboxPatch((-0.03, -0.03), 1.06, 1.06, boxstyle="round,pad=0,rounding_size=0.05",
                              fc="none", ec=PANEL_EDGE, lw=1.2, zorder=0.5)
        axis.add_patch(card)
        gradient = LinearSegmentedColormap.from_list("panel", [PANEL_BOTTOM, PANEL_TOP])
        image = axis.imshow(np.linspace(0, 1, 256)[:, None], cmap=gradient, origin="lower",
                            extent=(-0.03, 1.03, -0.03, 1.03), aspect="auto", zorder=0)
        image.set_clip_path(card)
        axis.set(xlim=(-0.04, 1.04), ylim=(-0.04, 1.04), aspect="equal")   # imshow resets it
    else:
        for spine in axis.spines.values():
            spine.set(ls=":", color="0.6")


def draw_nodes(axis, net, x, hollow, halo=True):
    free = np.setdiff1d(np.arange(len(x)), net["anchor"])
    face = SENSOR_FILL if hollow else SENSOR_COLOR
    if halo:   # soft glow behind every node
        axis.scatter(*x[free].T, s=520, c=SENSOR_HALO, alpha=0.35, linewidths=0, zorder=2)
        axis.scatter(*x[net["anchor"]].T, s=650, c=ANCHOR_HALO, alpha=0.4, linewidths=0, zorder=2)
    axis.scatter(*x[free].T, s=130, facecolors=face, edgecolors=SENSOR_COLOR, linewidths=2,
                 zorder=3)
    axis.scatter(*x[net["anchor"]].T, s=190, marker="D", c=ANCHOR_COLOR, edgecolors="white",
                 linewidths=1.5, zorder=4)


def draw_residual_edges(axis, net, x, keep=None, width=2.4):
    """Color each edge by its residual; draw only the edges in keep (default all)."""
    keep = np.arange(len(net["edges"])) if keep is None else np.atleast_1d(keep)
    axis.add_collection(LineCollection(x[net["edges"][keep]], array=residuals(net, x)[keep],
                                       cmap=CMAP, norm=NORM, linewidths=width, zorder=1))


def style_colorbar(bar):
    """Compact: a short heading instead of a side label, numbers only on the ticks."""
    bar.ax.set_title("residual", fontsize=TICK_SIZE, pad=10)
    bar.ax.tick_params(labelsize=TICK_SIZE)


def colorbar(figure, axis):
    bar = figure.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), ax=axis, extend="max", **COLORBAR)
    bar.set_ticks([0, 0.1, 0.2, 0.3], labels=["0", "0.1", "0.2", r"$\geq$0.3"])
    style_colorbar(bar)


def label(axis, xy, text, color, ha="center", weight="normal"):
    """Plain text, no box: place it beside the line it names, not on it."""
    axis.text(*xy, text, color=color, fontsize=TEXT_SIZE, ha=ha, va="center", zorder=5,
              fontweight=weight)



def legend(figure, *entries):
    handles = [Line2D([], [], label=text, **style) for text, style in entries]
    figure.legend(handles=handles, loc="outside lower center", ncols=len(handles),
                  frameon=False, fontsize=TEXT_SIZE)


SENSOR_HOLLOW = (r"sensor $x_i$ (unknown)",
                 dict(ls="", marker="o", ms=10, mfc=SENSOR_FILL, mec=SENSOR_COLOR, mew=2))
SENSOR_FILLED = (r"sensor $x_i$", dict(ls="", marker="o", ms=10, color=SENSOR_COLOR))
SENSOR_PLACED = (r"sensor $x_i$ (estimated)", SENSOR_FILLED[1])
ANCHOR = (r"anchor $a_i$ (known)", dict(ls="", marker="D", ms=10, color=ANCHOR_COLOR))


def toy_panel(title):
    """Input and output share one size and look."""
    figure = Figure(figsize=(6.6, 6.6), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    setup_axis(axis, title, tinted=True)
    return figure, axis




def save(figure, name):
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / name
    figure.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.15)
    print(f"PNG written to {path}")


def problem_definition_figure(net):
    """The input only: anchors, sensors and measured distances."""
    x, edges, wrong = net["positions"], net["edges"], net["wrong"]
    figure, axis = toy_panel("Input")

    # Edges are drawn where the sensors really are, only to show the graph.
    normal = np.delete(np.arange(len(edges)), wrong)
    axis.add_collection(LineCollection(x[edges[normal]], colors=EDGE_COLOR, linewidths=2.4,
                                       capstyle="round", zorder=1))
    axis.plot(*x[edges[wrong]].T, ls="--", lw=2.8, c=BAD_COLOR, zorder=2)
    draw_nodes(axis, net, x, hollow=True)
    sample = next(k for k in normal if edges[k, 0] >= len(net["anchor"]))
    label(axis, x[edges[sample]].mean(axis=0) + (-0.015, 0), r"$d_{ij}$", SENSOR_COLOR, ha="right")
    # Another pair (k, l), so the two labels never name the same i, j.
    # In the open gap right of the dashed edge, clear of the other edges.
    label(axis, x[edges[wrong]].mean(axis=0) + (0.05, 0.025), "wrong\n" r"$d_{kl}$", BAD_COLOR,
          weight="semibold")

    save(figure, "problem-definition.png")   # legend: problem-legend.png, shared with output


def problem_output_figure(net):
    """The output: positions x_i that make the residuals small. Edges are colored by their
    residual on the same scale as why-its-hard.png, so random start (orange) -> output (green)
    shows what minimizing does. The wrong distance stays dashed, as in the input."""
    x, edges, wrong = net["positions"], net["edges"], net["wrong"]
    figure, axis = toy_panel("Output")
    normal = np.delete(np.arange(len(edges)), wrong)
    draw_residual_edges(axis, net, x, keep=normal)
    axis.plot(*x[edges[wrong]].T, ls="--", lw=2.8, c=BAD_COLOR, zorder=2)
    draw_nodes(axis, net, x, hollow=False)
    free = np.setdiff1d(np.arange(len(x)), net["anchor"])
    label(axis, x[free[0]] + (-0.025, -0.045), r"$x_i\in\mathbb{R}^2$", SENSOR_COLOR, ha="right")
    # Minimizing f drives the residuals to zero. Put on the edge nearest the open area in
    # the middle of the network, text to its left.
    middle = np.linalg.norm(x[edges].mean(axis=1) - (0.52, 0.64), axis=1).argmin()
    label(axis, x[edges[middle]].mean(axis=0) + (-0.03, 0), r"$r_{ij}\approx 0$", FIT_COLOR,
          ha="right", weight="semibold")
    save(figure, "problem-output.png")


def problem_legend_figure():
    """One shared legend (two rows) for the input and output figures shown side by side."""
    # Legend fills column by column: top row = input entries, bottom row = output entries.
    entries = (SENSOR_HOLLOW, SENSOR_PLACED,
               (r"measured pair $(i,j)\in E$", dict(color=EDGE_COLOR, lw=2.4)),
               (r"fits: $r_{ij}=\|x_i-x_j\|_2-d_{ij}\approx 0$", dict(color=FIT_COLOR, lw=2.4)),
               (r"wrong $d_{ij}$", dict(color=BAD_COLOR, lw=2.8, ls="--")), ANCHOR)
    figure = Figure(figsize=(16, 1.1))
    FigureCanvasAgg(figure)
    figure.legend(handles=[Line2D([], [], label=text, **style) for text, style in entries],
                  loc="center", ncols=3, frameon=False, fontsize=TEXT_SIZE,
                  columnspacing=1.3, handlelength=1.6, handletextpad=0.5)
    save(figure, "problem-legend.png")


def why_its_hard_figure(net):
    figure = Figure(figsize=(7, 5.8), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    bad = int((residuals(net, net["x0"]) > FITS).sum())
    setup_axis(axis, "Random start", tinted=True)
    draw_residual_edges(axis, net, net["x0"])
    draw_nodes(axis, net, net["x0"], hollow=False)
    colorbar(figure, axis)
    show_objective(axis, net, net["x0"])
    save(figure, "why-its-hard.png")


def huber_figure(delta=1.0):
    t = np.linspace(-4 * delta, 4 * delta, 400)
    squared = t * t / 2
    huber = np.where(np.abs(t) <= delta, t * t / 2, delta * np.abs(t) - delta * delta / 2)

    figure = Figure(figsize=(7.4, 5.4), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot(t, squared, lw=2.4, c=SENSOR_COLOR, label=r"Squared  $t^2/2$")
    axis.plot(t, huber, lw=2.4, c=BAD_COLOR, label="Huber")
    axis.axvspan(-delta, delta, color="0.92", zorder=0)
    axis.text(0, 1.9, "same for\n" r"$|t|\leq\delta$", ha="center", va="top", fontsize=TICK_SIZE, color="0.35")
    axis.text(2.95 * delta, 0.3, r"slope $\delta$:" "\na wrong distance\ncosts little",
              ha="center", va="bottom", fontsize=TICK_SIZE, color=BAD_COLOR)
    axis.text(1.1 * delta, 7.4, "quadratic:\na wrong distance\ndominates",
              ha="left", va="top", fontsize=TICK_SIZE, color=SENSOR_COLOR)
    axis.set_xlabel(r"Residual $t=\|x_i-x_j\|_2-d_{ij}$", fontsize=TEXT_SIZE)
    axis.set_ylabel(r"Penalty $\rho(t)$", fontsize=TEXT_SIZE)
    axis.set_title("Squared vs Huber", fontsize=TITLE_SIZE)
    axis.tick_params(labelsize=TICK_SIZE)
    axis.set(
             xticks=[-4 * delta, -delta, 0, delta, 4 * delta],
             xticklabels=[r"$-4\delta$", r"$-\delta$", "0", r"$\delta$", r"$4\delta$"],
             ylim=(0, 9.2))
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="upper center", ncols=2, fontsize=TEXT_SIZE)
    save(figure, "huber-vs-squared.png")


def main():
    net = toy_network()
    problem_definition_figure(net)
    problem_output_figure(net)
    problem_legend_figure()
    why_its_hard_figure(net)
    huber_figure()


if __name__ == "__main__":
    main()
