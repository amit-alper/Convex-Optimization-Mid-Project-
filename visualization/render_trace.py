"""Render a saved localization trace with official projected scores."""

import argparse
import json
import sys
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from textwrap import fill

import numpy as np

from experiments.pipelines.convergence_trace import Trace
from experiments.pipelines.paths import COURSE, RESULTS
from experiments.pipelines.trace_diagnostics import collapsed_positions, objective_ratio


MAX_FRAMES = 32
FRAME_MS = 120
FINAL_FRAME_MS = 1500


def write_embedded_viewer(template_name, data, destination):
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name(template_name).read_text(encoding="utf-8")
    destination.write(template.replace("__VIEWER_DATA__", payload).encode("utf-8"))


def write_viewer(frames, destination):
    images = []
    for frame in frames:
        with BytesIO() as buffer:
            frame.save(buffer, format="PNG", optimize=True)
            images.append(b64encode(buffer.getvalue()).decode("ascii"))
    data = {"frames": images, "frameMs": FRAME_MS, "finalFrameMs": FINAL_FRAME_MS}
    write_embedded_viewer("trace_viewer.html", data, destination)


def render_trajectories(traces, problem, param, output, *, baselines=()):
    """Embed original elapsed times and separately score planar and lifted geometry."""
    if not traces or param.q != 2 or any(trace.instance != traces[0].instance for trace in traces):
        raise ValueError("interactive comparisons require traces of one planar instance")
    if any(not np.isfinite(value) or value < 0 for _, value in baselines):
        raise ValueError("reference objectives must be finite and nonnegative")

    def frame(x, elapsed, stage, **details):
        if x.shape == (param.n, 2):
            x = problem.project(x, param)
        elif (x.shape != (param.n, 3) or not np.array_equal(x[param.anchor, :2], param.anchor_pos)
              or np.any(x[param.anchor, 2] != 0)):
            raise ValueError("lifted snapshots must have the instance's nodes and zero-height fixed anchors")
        score = problem.objective(x, param)
        if not np.isfinite(score):
            raise ValueError("a trace snapshot has a nonfinite objective")
        return dict(time=elapsed, stage=stage, score=score, dimension=x.shape[1],
                    sensors=x[param.free].round(6).tolist(), **details)

    runs = []
    for trace in traces:
        if not trace.positions or any(x.shape != (param.n, 2) for x in trace.positions):
            raise ValueError("the main trace track must contain planar snapshots of the instance")
        planar = [frame(x, elapsed, stage, iteration=iteration) for x, elapsed, stage, iteration in zip(
            trace.positions, trace.elapsed_s, trace.stages, trace.iterations, strict=True)]
        lifting = [frame(item.positions, item.elapsed_s, item.stage, attempt=item.attempt) for item in trace.lifting]
        runs.append(dict(label=trace.label, planar=planar, lifting=lifting))

    data = dict(instance=traces[0].instance, anchors=param.anchor_pos.tolist(), runs=runs, baselines=baselines)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as destination:
        write_embedded_viewer("trajectory_viewer.html", data, destination)


def render_trace(trace, problem, param, output, *, baselines=()):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, NullFormatter
    from PIL import Image

    count = len(trace.positions)
    indices = np.linspace(0, count - 1, min(count, MAX_FRAMES), dtype=int)
    frame_indices = set(indices)
    positions, scores = [], []
    for i, snapshot in enumerate(trace.positions):
        projected = problem.project(snapshot, param)
        scores.append(problem.objective(projected, param))
        if i in frame_indices:
            positions.append(projected)
    reference = problem.objective(collapsed_positions(problem, param), param)
    if not np.isfinite(scores).all() or not np.isfinite(reference):
        raise ValueError("the trace or collapsed reference has a nonfinite objective")
    references = [("Collapsed reference", reference), *baselines]
    if any(not np.isfinite(value) or value < 0 for _, value in references):
        raise ValueError("reference objectives must be finite and nonnegative")
    objectives = [scores[i] for i in indices]
    elapsed = [trace.elapsed_s[i] for i in indices]
    if reference > 0:
        plotted_scores = [100 * (score / reference) for score in scores]
        references = [(label, 100 * (value / reference)) for label, value in references]
    else:
        plotted_scores = scores
    plotted_objectives = [plotted_scores[i] for i in indices]

    figure = Figure(figsize=(9.2, 4.2), dpi=105)
    canvas = FigureCanvasAgg(figure)
    spatial, history = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.07, right=0.97, bottom=0.19, top=0.78, wspace=0.32)
    figure.suptitle(fill(f"{trace.label} | {trace.instance}", width=80), y=0.96, weight="semibold")

    spatial.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), xlabel="x", ylabel="y",
                xticks=(0, 0.25, 0.5, 0.75, 1), yticks=(0, 0.25, 0.5, 0.75, 1))
    spatial.set_aspect("equal", adjustable="box")
    sensors = spatial.scatter(*positions[0][param.free, :2].T, s=9 if param.n > 200 else 24,
                              c="#284869", linewidths=0, label="Sensors")
    spatial.scatter(*positions[0][param.anchor, :2].T, s=60, marker="D", c="#ca4636",
                    edgecolors="white", linewidths=0.8, label="Anchors", zorder=3)
    spatial.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, frameon=False)

    visible_values = plotted_scores + [value for _, value in references]
    low, high = min(visible_values), max(visible_values)
    if low > 0:
        history.set_yscale("log")
        limits = (low / 1.1, high * 1.1)
    else:
        padding = (high - low) * 0.08 or max(abs(high) * 0.03, 1e-12)
        limits = (low - padding, high + padding)
    duration = elapsed[-1] or 1
    history.set(xlim=(-0.02 * duration, 1.02 * duration), ylim=limits,
                xlabel="Elapsed time (s)",
                ylabel="Objective (% of collapsed reference)" if reference > 0 else "Official objective")
    if reference > 0:
        history.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
        history.yaxis.set_minor_formatter(NullFormatter())
    history.grid(alpha=0.25)
    line, = history.plot([], [], color="#284869", linewidth=1.6)
    current, = history.plot([], [], "o", color="#ca4636", markersize=5)
    colors = ("#596d80", "#776126", "#347762")
    styles = ("--", "-.", ":")
    unit = "%" if reference > 0 else ""
    for i, (label, value) in enumerate(references):
        history.axhline(value, color=colors[i % len(colors)], linestyle=styles[i % len(styles)],
                        linewidth=1.2, label=f"{label} {value:.5g}{unit}")
    history.legend(loc="upper right", fontsize="small", frameon=False)

    frames = []
    for frame, (index, x, time, objective) in enumerate(zip(indices, positions, elapsed, objectives)):
        sensors.set_offsets(x[param.free, :2])
        spatial.set_title(f"Iteration {trace.iterations[index]:,}  |  {time:.3f} s")
        ratio = objective_ratio(objective, reference)
        percent = f"{100 * ratio:.4g}%" if ratio is not None else "n/a"
        history.set_title(f"Objective {objective:.8g}\nOf collapsed reference {percent}")
        line.set_data(elapsed[:frame + 1], plotted_objectives[:frame + 1])
        current.set_data([time], [plotted_objectives[frame]])
        canvas.draw()
        image = Image.fromarray(np.asarray(canvas.buffer_rgba()))
        frames.append(image.convert("P", palette=Image.Palette.ADAPTIVE))

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as destination:
        if output.suffix.lower() == ".gif":
            durations = [FRAME_MS] * (len(frames) - 1) + [FINAL_FRAME_MS]
            frames[0].save(destination, format="GIF", save_all=True, append_images=frames[1:],
                           duration=durations, loop=0)
        else:
            write_viewer(frames, destination)
    print(f"Saved {len(frames)} frames to {output}")
    print(f"Projected objective from {objectives[0]:.10g} to {objectives[-1]:.10g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+", metavar="TRACE", help="saved NPZ traces of the same instance")
    parser.add_argument("--interactive", action="store_true", help="use elapsed-time playback and 3D inspection")
    parser.add_argument("--output", type=Path, help="new HTML or GIF path (defaults to HTML in results/)")
    parser.add_argument("--baseline", nargs=2, metavar=("LABEL", "OBJECTIVE"), action="append",
                        default=[], help="add a measured benchmark objective to the plot")
    args = parser.parse_args()
    interactive = args.interactive or len(args.traces) > 1
    stem = args.traces[0].stem + ("-comparison" if len(args.traces) > 1 else "")
    output = args.output or RESULTS / f"{stem}.html"
    if output.suffix.lower() not in (".html", ".gif") or output.exists():
        parser.error("choose a new .html or .gif output path")
    if interactive and output.suffix.lower() != ".html":
        parser.error("interactive playback requires an .html output")

    try:
        traces = [Trace.load(path) for path in args.traces]
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"cannot load the trace ({error})")
    public = {path.name: path for path in (COURSE / "public").glob("*.npz")}
    trace = traces[0]
    if trace.instance not in public or not (COURSE / "problem.py").is_file():
        parser.error(f"cannot find public instance {trace.instance} in course_package/ (see README.md)")

    sys.path.insert(0, str(COURSE))
    import problem

    try:
        baselines = [(label, float(value)) for label, value in args.baseline]
        param = problem.load(public[trace.instance])
        if interactive:
            render_trajectories(traces, problem, param, output, baselines=baselines)
            print(f"Saved interactive playback to {output}")
        else:
            render_trace(trace, problem, param, output, baselines=baselines)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
