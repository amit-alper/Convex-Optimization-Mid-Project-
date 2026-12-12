"""Process flow charts, one per experiment, in the spirit of AlphaFold's architecture figure.

Each chart shows what the experiment does, one section per part (<part>.py), step by step, and
which file each branch writes. Box color is the step type (legend at the bottom); a dashed frame with a return arrow is
a repeated block (recycling). Output: results/<group>/NN-name/figures/process.png.

    python -B experiments/flowcharts.py          # all experiments
    python -B experiments/flowcharts.py 02 04    # only these
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import (  # noqa: E402
    AQUA, BLUE, MAGENTA, ORANGE, ROOT, SURFACE, TEXT, TEXT_2, YELLOW, plt,
)
from matplotlib.patches import FancyBboxPatch  # noqa: E402

GRAY = "#8a8f98"
KINDS = {  # kind: (color, legend label)
    "data": (GRAY, "input data"),
    "score": (YELLOW, "edge scoring"),
    "solve": (BLUE, "optimization step"),
    "loop": (MAGENTA, "repeated step (recycling)"),
    "measure": (ORANGE, "measurement / comparison"),
    "file": (AQUA, "saved output"),
}
WIDTH = 3.0          # box width in chart units
STEP = 2.75          # horizontal distance between columns
ROW = 0.72           # vertical scale of the row positions
SHRINK = 0.8         # box width scale
UNIT = 0.5           # inches per chart unit


def tint(color, amount=0.84):
    rgb = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(c + (1 - c) * amount for c in rgb)


class Chart:
    def __init__(self, title, subtitle):
        self.title, self.subtitle = title, subtitle
        self.boxes, self.arrows, self.frames, self.loops, self.notes = {}, [], [], [], []
        self.headers, self.prefix, self.cursor = [], "", 0.0

    def k(self, key):
        return self.prefix + key

    def part(self, label, build):
        """Add one part below the previous ones; build(chart) lays it out in its own coordinates."""
        first, first_note = len(self.boxes), len(self.notes)
        loops = len(self.loops)
        self.prefix = f"p{len(self.headers)}:"
        build(self)
        keys = list(self.boxes)[first:]
        _, low, _, high = self.bounds(keys, pad=0)
        shift = self.cursor - (high + 0.6)
        for key in keys:
            self.boxes[key]["y"] += shift
        self.notes[first_note:] = [(x, y + shift, t) for x, y, t in self.notes[first_note:]]
        self.headers.append((self.cursor + 0.35, label))
        self.cursor = low + shift - 0.4 - 0.6 * (len(self.loops) > loops) - 0.9

    def box(self, key, col, row, title, detail="", kind="solve", width=WIDTH):
        if kind == "file":
            width = max(width, 3.3)
        width *= SHRINK
        lines = detail.count("\n") + 1 if detail else 0
        height = 0.42 + 0.25 * lines
        self.boxes[self.k(key)] = dict(x=col * STEP, y=row * ROW, w=width, h=height, title=title, detail=detail,
                               kind=kind)

    def arrow(self, a, b, label=None, elbow=False):
        self.arrows.append((self.k(a), self.k(b), label, elbow))

    def frame(self, keys, label):
        self.frames.append(([self.k(key) for key in keys], label))

    def loop(self, keys, label):
        """A repeated block: dashed frame plus a return arrow from the last box to the first."""
        keys = [self.k(key) for key in keys]
        self.frames.append((keys, None))
        self.loops.append((keys, label))

    def note(self, col, row, text):
        self.notes.append((col * STEP, row * ROW, text))

    # geometry -------------------------------------------------------------------------------
    def edge_point(self, key, side):
        b = self.boxes[key]
        return {"left": (b["x"] - b["w"] / 2, b["y"]), "right": (b["x"] + b["w"] / 2, b["y"]),
                "top": (b["x"], b["y"] + b["h"] / 2), "bottom": (b["x"], b["y"] - b["h"] / 2)}[side]

    def bounds(self, keys, pad=0.22):
        xs = [v for k in keys for v in (self.boxes[k]["x"] - self.boxes[k]["w"] / 2,
                                          self.boxes[k]["x"] + self.boxes[k]["w"] / 2)]
        ys = [v for k in keys for v in (self.boxes[k]["y"] - self.boxes[k]["h"] / 2,
                                          self.boxes[k]["y"] + self.boxes[k]["h"] / 2)]
        return min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad

    def draw(self, path):
        x0, y0, x1, y1 = self.bounds(list(self.boxes), pad=0.5)
        used = [k for k in KINDS if any(b["kind"] == k for b in self.boxes.values())]
        legend_width = sum(0.8 + 0.115 * len(KINDS[k][1]) for k in used)
        self.legend_rows = 1 + int(legend_width > (x1 - x0 - 0.6))
        y0 -= 0.4 + 0.45 * self.legend_rows + 0.5 * bool(self.loops)            # legend, loop arcs
        y1 += 0.35 * any(label for _, label in self.frames)
        y1 = max([y1] + [y + 0.5 for y, _ in self.headers])
        header = 0.85
        fig = plt.figure(figsize=((x1 - x0) * UNIT, (y1 - y0) * UNIT + header), facecolor=SURFACE)
        top = 1 - header / fig.get_figheight()
        ax = fig.add_axes((0, 0, 1, top))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.axis("off")
        fig.text(0.01, 1 - 0.28 / fig.get_figheight(), self.title, ha="left", va="top",
                 fontsize=11.5, fontweight="bold", color=TEXT)
        fig.text(0.01, 1 - 0.55 / fig.get_figheight(), self.subtitle, ha="left", va="top",
                 fontsize=8.5, color=TEXT_2)

        for index, (y, label) in enumerate(self.headers):
            if index:
                ax.plot([x0 + 0.2, x1 - 0.2], [y + 0.32, y + 0.32], color=TEXT_2, linewidth=0.6, alpha=0.5)
            ax.text(x0 + 0.3, y, label, ha="left", va="center", fontsize=9, fontweight="bold", color=TEXT)

        for keys, label in self.frames:
            fx0, fy0, fx1, fy1 = self.bounds(keys, pad=0.3 if label else 0.12)
            ax.add_patch(FancyBboxPatch((fx0, fy0), fx1 - fx0, fy1 - fy0,
                                        boxstyle="round,pad=0,rounding_size=0.15", fill=False,
                                        edgecolor=TEXT_2, linestyle=(0, (4, 3)), linewidth=1.0))
            if label:
                ax.text(fx0 + 0.1, fy1 + 0.06, label, ha="left", va="bottom", fontsize=7.2,
                        color=TEXT_2, style="italic")

        for a, b, label, elbow in self.arrows:
            self.draw_arrow(ax, a, b, label, elbow)

        for keys, label in self.loops:
            fy0 = self.bounds(keys, pad=0.3)[1]
            (sx, sy), (ex, ey) = self.edge_point(keys[-1], "bottom"), self.edge_point(keys[0], "bottom")
            low = fy0 - 0.3
            ax.plot([sx, sx, ex], [sy, low, low], color=MAGENTA, linewidth=1.6, solid_capstyle="round")
            ax.annotate("", xy=(ex, ey), xytext=(ex, low),
                        arrowprops=dict(arrowstyle="-|>", color=MAGENTA, linewidth=1.6,
                                        shrinkA=0, shrinkB=0, mutation_scale=12))
            ax.text((sx + ex) / 2, low - 0.06, label, ha="center", va="top", fontsize=7.2,
                    color=TEXT, fontweight="bold")

        for b in self.boxes.values():
            color = KINDS[b["kind"]][0]
            ax.add_patch(FancyBboxPatch((b["x"] - b["w"] / 2, b["y"] - b["h"] / 2), b["w"], b["h"],
                                        boxstyle="round,pad=0,rounding_size=0.12",
                                        facecolor=tint(color), edgecolor=color, linewidth=1.4,
                                        zorder=3))
            top_y = b["y"] + b["h"] / 2
            ax.text(b["x"], top_y - 0.1, b["title"], ha="center", va="top", fontsize=7.6,
                    fontweight="bold", color=TEXT, zorder=4)
            if b["detail"]:
                ax.text(b["x"], top_y - 0.38, b["detail"], ha="center", va="top", fontsize=6.4,
                        color=TEXT, linespacing=1.25, zorder=4)

        for x, y, text in self.notes:
            ax.text(x, y, text, ha="center", va="center", fontsize=7.4, color=TEXT_2, style="italic")

        used = [k for k in KINDS if any(b["kind"] == k for b in self.boxes.values())]
        lx, ly = x0 + 0.3, y0 + 0.4 + self.legend_rows * 0.5 - 0.5
        for kind in used:
            color, label = KINDS[kind]
            width = 0.8 + 0.115 * len(label)
            if lx + width > x1:
                lx, ly = x0 + 0.3, ly - 0.5
            ax.add_patch(FancyBboxPatch((lx, ly - 0.12), 0.38, 0.24, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=tint(color), edgecolor=color, linewidth=1.2))
            ax.text(lx + 0.5, ly, label, ha="left", va="center", fontsize=7.4, color=TEXT)
            lx += width
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130, facecolor=SURFACE)
        plt.close(fig)

    def draw_arrow(self, ax, a, b, label, elbow):
        A, B = self.boxes[a], self.boxes[b]
        props = dict(arrowstyle="-|>", color=TEXT_2, linewidth=1.2, shrinkA=0, shrinkB=0,
                     mutation_scale=11)
        if elbow:                                     # down from a, across, down into b
            (sx, sy), (ex, ey) = self.edge_point(a, "bottom"), self.edge_point(b, "top")
            mid = (sy + ey) / 2
            ax.plot([sx, sx, ex], [sy, mid, mid], color=TEXT_2, linewidth=1.2)
            ax.annotate("", xy=(ex, ey), xytext=(ex, mid), arrowprops=props)
            start, end = (sx, mid), (ex, mid)
        elif B["x"] - A["x"] > (A["w"] + B["w"]) / 2 - 1e-9:
            start, end = self.edge_point(a, "right"), self.edge_point(b, "left")
            ax.annotate("", xy=end, xytext=start, arrowprops=props)
        else:
            down = B["y"] < A["y"]
            start = self.edge_point(a, "bottom" if down else "top")
            end = self.edge_point(b, "top" if down else "bottom")
            ax.annotate("", xy=end, xytext=start, arrowprops=props)
        if label:
            ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.1, label, ha="center",
                    va="bottom", fontsize=7.6, color=TEXT_2, zorder=5,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.6))


SUBTITLE = "Process flow, one section per part. Box color = step type; a dashed frame with a return arrow repeats."


def part_01(c):
    c.box("inst", 0, 2.0, "12 public instances", "measured distances d,\nanchors, the box", "data")
    c.box("tri", 1, 4.0, "Triangle check", "flag an edge if >= 50% of\nits triangles violate\na + b >= c", "score")
    c.box("conn", 1, 2.0, "Connectivity", "components, hops to\nthe nearest anchor", "measure")
    c.box("chain", 1, 0.2, "Trilateration chain", "grow from best seed triangle;\njoin with 3 placed neighbors", "measure")
    c.box("base", 1, -1.8, "Both baselines, 5 s", "course runner:\nMDS + PGD, LM from x0", "solve")
    c.box("stated", 2, 4.0, "Flagged vs stated", "flagged share against the\nhandout's wrong-distance rate", "measure")
    c.box("cover", 2, 0.2, "With / without flags", "coverage over all edges vs\nedges left after removing flags", "measure")
    c.box("resid", 2, -1.8, "Residuals vs flags", "share |r| > delta; position\ndisagreement between baselines", "measure")
    c.box("f1", 3, 4.0, "flagged-vs-stated.png", "", "file")
    c.box("f2", 3, 2.0, "graph-properties.csv", "graph-report.md", "file")
    c.box("f3", 3, 0.2, "trilateration-coverage.png", "", "file")
    c.box("f4", 3, -1.8, "graph-report-baselines-5s.md", "", "file", width=3.5)
    for k in ("tri", "conn", "chain", "base"):
        c.arrow("inst", k)
    c.arrow("tri", "stated"); c.arrow("stated", "f1"); c.arrow("conn", "f2")
    c.arrow("chain", "cover"); c.arrow("cover", "f3"); c.arrow("base", "resid"); c.arrow("resid", "f4")
    c.frame(["tri", "conn", "chain", "stated", "cover"], "step 1 + 3: distances only, no solver")


def part_02(c):
    c.box("inst", 0, 2.0, "12 public instances", "measured distances d", "data")
    c.box("tv", 1, 3.8, "triangle_violation", "share of the edge's triangles\nthat violate the inequality", "score")
    c.box("tb", 1, 2.0, "triangle_blame", "iterative: a violated triangle\nblames its likeliest edge", "score")
    c.box("br", 1, 0.2, "beyond_range", "1 if d > R, else abstain;\nR from the length histogram", "score")
    c.box("ens", 2, 2.0, "Ensemble", "weighted mean of the votes;\nnan = abstain", "score")
    c.box("cat", 3, 3.2, "Category per edge", "trusted < 0.3 <= uncertain\n< 0.7 <= suspect", "score")
    c.box("rec", 3, 0.8, "Recall on too-long edges", "share of edges with d > R\nscored >= 0.5, per detector", "measure")
    c.box("f1", 4, 3.2, "edge-lengths.png", "detectors.csv", "file")
    c.box("f2", 4, 0.8, "too-long-recall.png", "outlier-report.md", "file")
    for k in ("tv", "tb", "br"):
        c.arrow("inst", k); c.arrow(k, "ens")
    c.arrow("ens", "cat"); c.arrow("ens", "rec"); c.arrow("cat", "f1"); c.arrow("rec", "f2")
    c.frame(["tv", "tb", "br"], "graph detectors (any teammate can register more)")


def part_03(c):
    c.box("inst", 0, 2.0, "B_1, C_1, D_1", "measured distances d", "data")
    c.box("det", 1, 2.0, "Graph detectors", "ensemble score s\nper edge", "score")
    c.box("w", 2, 2.0, "Edge weights", "w = floor + (1 - floor)(1 - s)^p\n6 settings of floor, p, cycles", "score", width=3.3)
    c.box("mds", 3, 2.0, "Trusted MDS start", "paths over d / w,\nclassical MDS, align anchors", "solve")
    c.box("wlm", 4, 2.0, "Weighted LM", "minimize sum w rho(r)", "loop")
    c.box("rs", 5, 2.0, "Re-score", "graph detectors +\nlarge_residual at x", "loop")
    c.box("pol", 6, 2.0, "Official polish", "LM on the graded\nobjective", "solve")
    c.box("best", 7, 2.0, "Best stage", "lowest official objective,\n/ best baseline at 5 s", "measure")
    c.box("f", 8, 2.0, "weight-sweep.png", "weight-sweep.csv", "file")
    for a, b in (("inst", "det"), ("det", "w"), ("w", "mds"), ("mds", "wlm"), ("wlm", "rs"),
                 ("rs", "pol"), ("pol", "best"), ("best", "f")):
        c.arrow(a, b)
    c.loop(["wlm", "rs"], "x cycles (1, 3, or 6), new weights each time")


def part_04(c):
    c.box("inst", 0, 2.25, "9 instances", "B_1 ... D_3", "data")
    rows = {"a": 4.5, "b": 3.0, "c": 1.5, "d": 0.0}
    c.box("a0", 1, 4.5, "(a) baseline MDS", "shortest paths over d", "solve")
    c.box("b0", 1, 3.0, "(b) trusted MDS", "paths over d / w", "solve")
    c.box("c0", 1, 1.5, "(c) trusted MDS", "paths over d / w", "solve")
    c.box("d0", 1, 0.0, "(d) course x0", "random, no MDS", "data")
    c.box("a1", 2, 4.5, "LM", "official objective", "solve")
    c.box("b1", 2, 3.0, "LM", "official objective", "solve")
    c.box("c1", 2, 1.5, "3 weighted LM cycles", "re-score between cycles", "loop")
    c.box("d1", 2, 0.0, "3 weighted LM cycles", "re-score between cycles", "loop")
    c.box("c2", 3, 1.5, "Official polish", "LM", "solve")
    c.box("d2", 3, 0.0, "Official polish", "LM", "solve")
    c.box("best", 4, 2.25, "Best stage per pipeline", "official objective,\n/ best baseline at 5 s", "measure")
    c.box("f", 5, 2.25, "components.png", "components.csv", "file")
    for k in rows:
        c.arrow("inst", f"{k}0")
        c.arrow(f"{k}0", f"{k}1")
    c.arrow("c1", "c2"); c.arrow("d1", "d2")
    for k in ("a1", "b1", "c2", "d2"):
        c.arrow(k, "best")
    c.arrow("best", "f")
    c.note(2, -1.0, "(a) vs (b): the start;  (b) vs (c): the cycles;  (c) vs (d): MDS vs x0")


def part_05(c):
    c.box("i1", 0, 2.6, "12 public instances", "A-D, 3 each", "data")
    c.box("r1", 1, 2.6, "Course runner", "separate process, 1 thread,\n5 s and 20 s budgets", "solve")
    c.box("s1", 2, 2.6, "5 solvers", "2 baselines, mds_lm,\ntrusted_mds_lm, trust_recycle", "solve")
    c.box("m1", 3, 2.6, "Objective / best baseline", "per instance and budget", "measure")
    c.box("f1", 4, 2.6, "ratio-to-best-baseline.png", "benchmark.csv", "file", width=3.3)
    c.box("i2", 0, 0.0, "A_1, B_1, C_1, D_1", "", "data")
    c.box("r2", 1, 0.0, "Course runner, 20 s", "positions projected\nas graded", "solve")
    c.box("s2", 2, 0.0, "3 solvers", "2 baselines +\ntrusted_mds_lm", "solve")
    c.box("m2", 3, 0.0, "Draw positions", "red = edges with |r| > delta", "measure")
    c.box("f2", 4, 0.0, "layout-<inst>-20s.png", "layout-<inst>-20s.npz", "file", width=3.3)
    for row in "12":
        for a, b in (("i", "r"), ("r", "s"), ("s", "m"), ("m", "f")):
            c.arrow(a + row, b + row)
    c.frame(["i1", "r1", "s1", "m1", "f1"], "step 1: benchmark (about 25 minutes)")
    c.frame(["i2", "r2", "s2", "m2", "f2"], "step 2: layouts (about 4 minutes)")


def part_06(c):
    c.box("inst", 0, 1.6, "B_1, C_1, D_1", "", "data")
    c.box("sol", 1, 2.8, "trusted_mds_lm, 20 s", "course runner", "solve")
    c.box("det", 1, 0.4, "Graph detectors", "trusted edge:\nensemble score < 0.3", "score")
    c.box("res", 2, 1.6, "Residuals on trusted edges", "r = ||xi - xj|| - d", "measure", width=3.3)
    c.box("str", 3, 1.6, "Node strain", "share of a node's trusted\nedges with |r| > delta", "measure")
    c.box("f", 4, 1.6, "strain-<inst>-20s.png", "strain.csv, positions .npy", "file", width=3.3)
    c.arrow("inst", "sol"); c.arrow("inst", "det"); c.arrow("sol", "res", "positions x")
    c.arrow("det", "res"); c.arrow("res", "str"); c.arrow("str", "f")


def part_07(c):
    c.box("inst", 0, 2.0, "A_1, A_2, A_3", "1% noise, no wrong distances", "data")
    c.box("ours", 1, 3.9, "Ours", "trusted_mds_lm, 5 s", "solve")
    c.box("rnd", 1, 2.0, "300 random starts", "uniform in the box", "data")
    c.box("lm", 2, 2.0, "LM, 0.3 s each", "official objective", "solve")
    c.box("noise", 1, 0.1, "Noise reference", "0.5 mean((0.01 d)^2)\nx (m - 2 free) / m", "measure")
    c.box("cmp", 3, 2.0, "Compare", "best of 300 vs ours; share\nreaching ours; gradient at ours", "measure", width=3.3)
    c.box("f", 4, 2.0, "random-restarts.png", "summary.csv,\nrandom-starts.csv", "file")
    c.arrow("inst", "ours"); c.arrow("inst", "rnd"); c.arrow("inst", "noise"); c.arrow("rnd", "lm")
    c.arrow("ours", "cmp"); c.arrow("lm", "cmp"); c.arrow("noise", "cmp"); c.arrow("cmp", "f")


def part_08(c):
    c.box("inst", 0, 2.4, "9 instances", "B_1 ... D_3", "data")
    c.box("start", 1, 2.4, "Start", "course x0, or baseline MDS\n(its time counts)", "data")
    c.box("plain", 2, 4.6, "Plain LM", "official objective", "solve")
    c.box("p1", 2, 2.4, "Score + prune", "drop score >= 0.7;\neach sensor keeps >= 3", "score")
    c.box("k1", 3, 2.4, "LM on kept edges", "removed edges: no pull", "solve")
    c.box("o1", 4, 2.4, "Official polish", "LM, all edges", "solve")
    c.box("p2", 2, 0.0, "Score + prune", "graph detectors", "score")
    c.box("k2", 3, 0.0, "LM on kept edges", "", "loop")
    c.box("r2", 4, 0.0, "Re-score + prune", "+ residuals at x;\nedges can come back", "loop")
    c.box("o2", 5, 0.0, "Official polish", "LM, all edges", "solve")
    c.box("best", 6, 2.4, "Best stage", "official objective,\n/ best baseline at 5 s", "measure")
    c.box("f", 7, 2.4, "pruning.png", "pruning.csv", "file")
    for k in ("plain", "p1", "p2"):
        c.arrow("start", k)
    c.arrow("inst", "start"); c.arrow("p1", "k1"); c.arrow("k1", "o1"); c.arrow("p2", "k2")
    c.arrow("k2", "r2"); c.arrow("r2", "o2")
    for k in ("plain", "o1", "o2"):
        c.arrow(k, "best")
    c.arrow("best", "f")
    c.frame(["plain"], "control")
    c.frame(["p1", "k1", "o1"], "prune once")
    c.frame(["p2", "k2", "r2", "o2"], "prune + refine")
    c.loop(["k2", "r2"], "x 3 rounds")


def part_09(c):
    c.box("inst", 0, 2.0, "12 public instances", "measured distances d,\nanchors, n", "data")
    c.box("hist", 1, 3.0, "Distance histogram", "R_hat = max(d) / 2;\ndelta / R_hat; tail share", "measure")
    c.box("reg", 1, 1.0, "Region calibration", "disk graph of radius R_hat\nin candidate regions", "measure")
    c.box("cmp", 2, 1.0, "Degree vs public", "simulated mean degree\nagainst the public one", "measure")
    c.box("f1", 3, 3.0, "distances.csv", "distance-histograms.png", "file")
    c.box("f2", 3, 1.0, "regions.csv", "", "file")
    c.arrow("inst", "hist"); c.arrow("hist", "f1"); c.arrow("hist", "reg")
    c.arrow("reg", "cmp"); c.arrow("cmp", "f2")


def part_10(c):
    c.box("inst", 0, 2.0, "12 public instances", "family, n, mean degree", "data")
    c.box("twin", 1, 2.0, "Synthetic twins", "4 noise models x 2 seeds\n(experiments.pipelines.synthetic)", "data")
    c.box("stat", 2, 2.0, "Truth-free statistics", "degrees, d quantiles, triangles,\nanchor hops, KS to public",
          "measure", width=3.3)
    c.box("f", 3, 2.0, "fingerprint.csv", "fingerprint.png", "file")
    c.arrow("inst", "twin"); c.arrow("twin", "stat"); c.arrow("stat", "f")


def part_11(c):
    c.box("inst", 0, 2.0, "Public + twins", "2 noise models, seed 0", "data")
    c.box("solve", 1, 2.0, "Reviewed solver, 5 s", "combined lifting,\nin-process, 1 thread", "solve")
    c.box("cmp", 2, 2.0, "Objective level", "objective / R_hat^2, |r| > delta;\ntwins: error vs x_true",
          "measure", width=3.3)
    c.box("f", 3, 2.0, "objective-level.csv", "objective-level.png", "file")
    c.arrow("inst", "solve"); c.arrow("solve", "cmp"); c.arrow("cmp", "f")


def part_12(c):
    c.box("spec", 0, 2.0, "Suite settings", "A, B, C, D, H0-H5;\nn up to 5000; 3 seeds", "data")
    c.box("gen", 1, 2.0, "Generate", "region, disk graph, repair,\nanchors, noise, x0", "data")
    c.box("f1", 2, 3.0, "instances/*.npz", "not tracked by Git", "file")
    c.box("f2", 2, 1.0, "manifest.csv", "suite-layouts.png", "file")
    c.arrow("spec", "gen"); c.arrow("gen", "f1"); c.arrow("gen", "f2")


def part_13(c):
    c.box("inst", 0, 2.0, "57 suite instances", "A, B, C, D, H0-H5;\nn up to 5000", "data")
    c.box("run", 1, 2.0, "Course runner", "reviewed solver, 5 s and 20 s;\nfresh process, one thread", "solve",
          width=3.3)
    c.box("cmp", 2, 2.0, "Safety and gap", "status, time / budget, memory;\n5 s -> 20 s gap; error vs x_true",
          "measure", width=3.3)
    c.box("f", 3, 2.0, "scaling.csv", "scaling.md, scaling.png", "file")
    c.arrow("inst", "run"); c.arrow("run", "cmp"); c.arrow("cmp", "f")


def part_14(c):
    c.box("inst", 0, 2.0, "Seed 0 of 19 configs", "", "data")
    c.box("run", 1, 2.0, "probe.py", "reviewed solver, 5 s and 20 s;\nfresh process, budget log", "solve")
    c.box("cmp", 2, 2.0, "Stage end times", "init, warm-up, GNC (mu = 1?),\npolish, lift status", "measure")
    c.box("f", 3, 2.0, "stages.csv", "stages.md, stages.png", "file")
    c.arrow("inst", "run"); c.arrow("run", "cmp"); c.arrow("cmp", "f")


def part_15(c):
    c.box("inst", 0, 2.0, "10 configs x 3 seeds", "n = 5000 and public sizes", "data")
    c.box("run", 1, 2.0, "probe.py --factor N", "5 s recipe, time settings x N;\nN = 0.5, 1, 2", "solve")
    c.box("cmp", 2, 2.0, "Gain over N = 1", "2x slower machine,\n2x faster solver", "measure")
    c.box("f", 3, 2.0, "slow-machine.csv", "slow-machine.md, .png", "file")
    c.arrow("inst", "run"); c.arrow("run", "cmp"); c.arrow("cmp", "f")


def part_16(c):
    c.box("inst", 0, 2.0, "18 instances", "B, C, D; 2 sizes x 3 seeds;\n2 noise models", "data")
    c.box("rev", 1, 3.9, "Reviewed, 5 s", "its own start", "solve")
    c.box("tf", 1, 2.0, "Recipe from truth", "x_true + 0.1 R noise", "solve")
    c.box("tl", 1, 0.1, "truth_local", "polish from x_true", "solve")
    c.box("cmp", 2, 2.0, "Solver or data?", "objective vs truth_local;\nerrors on 2-hop patches",
          "measure", width=3.3)
    c.box("f", 3, 2.0, "accuracy.csv", "accuracy.md, accuracy.png", "file")
    for k in ("rev", "tf", "tl"):
        c.arrow("inst", k); c.arrow(k, "cmp")
    c.arrow("cmp", "f")


def part_17(c):
    c.box("inst", 0, 2.0, "07's instances", "B, C, D; 18 x 2 noise", "data")
    c.box("start", 1, 2.0, "One of 6 starts", "reviewed, hop_mds, rubber,\ntrust_aware, trusted, affine",
          "data", width=3.3)
    c.box("rec", 2, 2.0, "Reviewed recipe", "5 s: warm-up, GNC,\npolish, lift", "solve")
    c.box("cmp", 3, 2.0, "Gap to truth_local", "paired change\nvs reviewed", "measure")
    c.box("f", 4, 2.0, "start-scan.csv", "start-scan.md, .png", "file")
    c.arrow("inst", "start"); c.arrow("start", "rec"); c.arrow("rec", "cmp"); c.arrow("cmp", "f")


def part_18(c):
    c.box("inst", 0, 2.0, "07's instances", "B, C, D; 18 x 2 noise", "data")
    c.box("det", 1, 2.0, "Graph detectors", "trust w per edge", "score")
    c.box("path", 2, 2.0, "Landmark paths", "400 landmarks;\nlengths d / w", "measure")
    c.box("lmds", 3, 2.0, "Landmark MDS", "place every node;\nfit to anchors", "solve")
    c.box("rec", 4, 2.0, "Reviewed recipe", "5 s, fresh process", "solve")
    c.box("cmp", 5, 2.0, "Gap to truth_local", "vs reviewed; full\ntrusted MDS if n<=2000", "measure")
    c.box("f", 6, 2.0, "landmark-scan.csv", "landmark-scan.md, .png", "file")
    c.arrow("inst", "det"); c.arrow("det", "path"); c.arrow("path", "lmds"); c.arrow("lmds", "rec")
    c.arrow("rec", "cmp"); c.arrow("cmp", "f")


CHARTS = {
    "01-graph-and-outliers": ("01  Graph structure and outliers: process", [
        ("graph_structure.py: triangle flags, connectivity, trilateration, baseline fit (no ground truth)", part_01),
        ("outlier_ensemble.py: the detector ensemble (no solver runs)", part_02)]),
    "02-refinement-ablations": ("02  Refinement ablations: process", [
        ("weight_sweep.py: weight shape and cycle count, in-process, 5 s", part_03),
        ("recycling.py: trusted start vs weighted cycles, in-process, 5 s", part_04),
        ("edge_pruning.py: removing suspect edges, no trusted start, in-process, 5 s", part_08)]),
    "03-benchmark-and-layouts": ("03  Benchmark and layouts: process", [
        ("benchmark.py: exactly as graded (course runner)", part_05),
        ("fold_strain.py: where trusted edges stay unfit", part_06)]),
    "04-a-optimality": ("04  Type A optimality: process", [
        ("run.py: squared loss, as the handout specifies for A", part_07)]),
    "07-synthetic-data": ("07  Synthetic data: process", [
        ("measurement_model.py: how the public instances were made (no solver)", part_09),
        ("fingerprint.py: public against twins under four noise models (no solver)", part_10),
        ("objective_level.py: reviewed solver at 5 s on public and twins, in-process", part_11),
        ("generate.py: the instance suite for the next milestones", part_12),
        ("M1 scaling.py: safety and the 5 s -> 20 s gap as graded (course runner)", part_13),
        ("M1 stages.py: where the time goes, fresh process", part_14),
        ("M1 slow_machine.py: the 5 s solver emulated 2x slower and 2x faster", part_15),
        ("M2 accuracy.py: solver or data failure, against the truth's local minimum", part_16)]),
    "08-start-ideas": ("08  Start ideas: process", [
        ("start_scan.py: the starts we already have, reviewed recipe after each", part_17),
        ("landmark_scan.py: trusted MDS with landmark shortest paths", part_18)]),
}


# Folder of each experiment: experiments/<group>/NN-name/, outputs in results/<group>/NN-name/.
GROUP = {"01-graph-and-outliers": "graph-and-outliers", "02-refinement-ablations": "graph-and-outliers",
         "03-benchmark-and-layouts": "starts", "04-a-optimality": "validation",
         "07-synthetic-data": "validation", "08-start-ideas": "starts"}


def main(selected):
    for name, (title, parts) in CHARTS.items():
        if selected and name[:2] not in selected:
            continue
        chart = Chart(title, SUBTITLE)
        for label, build in parts:
            chart.part(label, build)
        path = ROOT / "results" / GROUP[name] / name / "figures" / "process.png"
        chart.draw(path)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main(sys.argv[1:])
