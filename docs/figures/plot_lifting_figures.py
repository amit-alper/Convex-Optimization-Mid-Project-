"""Render the overview figures from geometry and five archived C_1 snapshots."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import numpy as np


HERE = Path(__file__).resolve().parent
INK = "#182e42"
MUTED = "#4c6074"
ANCHOR = "#a63229"
ORBIT = "#1d6392"
PLANE = "#e9f0f5"


def draw_anchor_rotation(output):
    """Show a semicircular orbit about the axis through two fixed anchors."""
    a, b, s, radius = .12, .88, .45, .26
    theta = np.linspace(0., np.pi, 181)
    orbit = np.column_stack((np.full_like(theta, s),
                             radius * np.cos(theta), radius * np.sin(theta)))
    anchors = np.array([[a, 0., 0.], [b, 0., 0.]])
    distances = np.linalg.norm(orbit[:, None, :] - anchors, axis=2)
    np.testing.assert_allclose(distances, np.broadcast_to(distances[0], distances.shape), atol=1e-14)

    figure = plt.figure(figsize=(10.8, 4.2), layout="constrained")
    figure.suptitle("A sensor can move around the axis through two fixed anchors",
                    color=INK, fontsize=15, weight="bold")
    grid = figure.add_gridspec(1, 2, width_ratios=(1.55, 1))
    scene = figure.add_subplot(grid[0], projection="3d", computed_zorder=False)
    x, y = np.meshgrid([.02, .98], [-.36, .36])
    scene.plot_surface(x, y, np.zeros_like(x), color=PLANE, alpha=.65, shade=False, zorder=0)
    scene.plot(*anchors.T, color=ANCHOR, linewidth=2.)
    scene.scatter(*anchors.T, color=ANCHOR, marker="D", s=42, depthshade=False, zorder=4)
    scene.plot(*orbit.T, color=ORBIT, linewidth=3.)
    samples = orbit[[0, 90, 180]]
    scene.scatter(*samples.T, color=ORBIT, s=35, depthshade=False, zorder=4)
    for anchor in anchors:
        for sample in samples[:2]:
            scene.plot(*np.stack((anchor, sample)).T, color=MUTED, linestyle="--",
                       linewidth=.9, alpha=.7)
    scene.text(a-.06, 0., .025, "A", color=ANCHOR, weight="bold")
    scene.text(b+.02, 0., .025, "B", color=ANCHOR, weight="bold")
    scene.text(s, radius+.02, .02, "Start", color=ORBIT, weight="bold")
    scene.text(s, .02, radius+.025, "Lifted", color=ORBIT, weight="bold")
    scene.text(s+.06, -radius-.065, .02, "Reflected", color=ORBIT, weight="bold")
    scene.set(xlim=(0., 1.), ylim=(-.4, .4), zlim=(0., .36))
    scene.set_box_aspect((1., .8, .36))
    scene.set_proj_type("ortho")
    scene.view_init(elev=24, azim=-55)
    scene.set_axis_off()
    scene.set_title("Fixed anchors in the original plane", color=MUTED, fontsize=11)

    section = figure.add_subplot(grid[1])
    section.set_title("Looking along the anchor axis", color=MUTED, fontsize=11)
    section.axhline(0., color="#a3b6c8", linewidth=1.2)
    section.plot(orbit[:, 1], orbit[:, 2], color=ORBIT, linewidth=2.8)
    section.scatter(samples[:, 1], samples[:, 2], color=ORBIT, s=29, zorder=3)
    section.scatter([0.], [0.], color=ANCHOR, marker="D", s=32, zorder=3)
    section.plot([0., samples[1, 1]], [0., samples[1, 2]], "--", color=MUTED, linewidth=1.)
    section.annotate("radius r", (.016, .124), color=MUTED, fontsize=10)
    section.annotate("A and B project here", (0., 0.), (0., -.065), ha="center",
                     color=ANCHOR, fontsize=9)
    section.annotate("Start", (radius, 0.), (radius, -.037), ha="center", color=ORBIT)
    section.annotate("Reflected", (-radius, 0.), (-radius, -.037), ha="center", color=ORBIT)
    section.annotate("", orbit[59, 1:], orbit[50, 1:], arrowprops={"arrowstyle": "->", "color": ORBIT, "lw": 2.})
    section.set(xlim=(-.37, .37), ylim=(-.084, .34), aspect="equal", xlabel="Cross-axis displacement y", ylabel="Height z")
    section.spines[["top", "right"]].set_visible(False)
    figure.savefig(output / "two-anchor-rotation.png", dpi=180, facecolor="white")
    plt.close(figure)


def project_for_figure(x):
    """Use the same orthographic projection and unit scale in every panel."""
    yaw, pitch = np.deg2rad([16., 39.])
    a, b = x[:, 0] - .5, x[:, 1] - .5
    across = a * np.cos(yaw) - b * np.sin(yaw)
    depth = a * np.sin(yaw) + b * np.cos(yaw)
    up = depth * np.sin(pitch) + x[:, 2] * np.cos(pitch)
    return across, up


def draw_c1_recovery(output):
    """Plot the recorded incumbent, 3D stage endpoints, and retained planar point."""
    with np.load(HERE / "c1-lifting-frames.npz", allow_pickle=False) as data:
        snapshots = data["positions"]
        dimensions = data["dimensions"]
        elapsed = data["elapsed_s"]
        scores = data["scores"]
        anchor, free = data["anchor"], data["free"]

    titles = (
        "A  Planar incumbent",
        "B  Bounded 3D lift",
        "C  Height bound h/2",
        "D  Height bound h/8",
        "E  Retained planar point",
    )
    figure, axes = plt.subplots(2, 3, figsize=(12., 6.2), layout="constrained")
    figure.suptitle("C_1 under the 20-second budget  ·  First recorded lifting attempt",
                    color=INK, fontsize=16, weight="bold")
    normalizer = Normalize(vmin=-.075, vmax=.075)
    palette = LinearSegmentedColormap.from_list("height", ["#255a97", "#657488", "#ce6528"])
    plane = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 0.]])
    for axis, x, dimension, time, score, title in zip(
        axes.flat[:5], snapshots, dimensions, elapsed, scores, titles, strict=True,
    ):
        axis.fill(*project_for_figure(plane), facecolor=PLANE, edgecolor="#c5d3df", linewidth=1.)
        axis.scatter(*project_for_figure(x[free]), c=x[free, 2], cmap=palette, norm=normalizer,
                     s=4., alpha=.87, linewidths=0.)
        axis.scatter(*project_for_figure(x[anchor]), c=ANCHOR, marker="D", s=33,
                     linewidths=.6, edgecolors="white", zorder=3)
        kind = "official planar loss" if dimension == 2 else "lifted loss"
        axis.set_title(title, loc="left", color=INK, fontsize=12, weight="bold")
        axis.text(0., .99, f"{time:.3f} s  ·  {kind} {score:.6e}",
                  transform=axis.transAxes, va="top", color=MUTED, fontsize=9.5)
        axis.set(xlim=(-.65, .65), ylim=(-.43, .45), aspect="equal")
        axis.set_axis_off()

    legend_axis = axes.flat[5]
    legend_axis.set_axis_off()
    legend_axis.text(.05, .77, "Shared view and scale", weight="bold", fontsize=12,
                     color=INK, transform=legend_axis.transAxes)
    diamond = Line2D([], [], marker="D", color=ANCHOR, linestyle="none", markersize=6,
                     label="Fixed anchor at height zero")
    legend_axis.legend(handles=[diamond], frameon=False, loc="upper left",
                       bbox_to_anchor=(.04, .69), labelcolor=INK)
    scale_axis = legend_axis.inset_axes([.08, .46, .79, .075])
    figure.colorbar(plt.cm.ScalarMappable(norm=normalizer, cmap=palette), cax=scale_axis,
                    orientation="horizontal", ticks=[-.075, 0., .075], label="Sensor height z")
    legend_axis.text(.05, .16, "Lifted loss uses 3D distances.\nThe course grades the planar return.",
                     fontsize=10, color=MUTED, transform=legend_axis.transAxes)
    figure.savefig(output / "c1-lifting-recovery.png", dpi=180, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    draw_anchor_rotation(output)
    draw_c1_recovery(output)


if __name__ == "__main__":
    main()
