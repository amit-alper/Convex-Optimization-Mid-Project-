"""Process flow charts, one per experiment, in the spirit of AlphaFold's architecture figure.

Each chart shows what the experiment's run.py does, step by step, and which file each branch
writes. Box color is the step type (legend at the bottom); a dashed frame with a return arrow is
a repeated block (recycling). Output: results/NN-name/figures/process.png.

    python -B experiments/flowcharts.py          # all experiments
    python -B experiments/flowcharts.py 04 08    # only these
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
STEP = 3.6           # horizontal distance between columns
UNIT = 0.62          # inches per chart unit


def tint(color, amount=0.84):
    rgb = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(c + (1 - c) * amount for c in rgb)


class Chart:
    def __init__(self, title, subtitle):
        self.title, self.subtitle = title, subtitle
        self.boxes, self.arrows, self.frames, self.loops, self.notes = {}, [], [], [], []

    def box(self, key, col, row, title, detail="", kind="solve", width=WIDTH):
        lines = detail.count("\n") + 1 if detail else 0
        height = 0.55 + 0.3 * lines
        self.boxes[key] = dict(x=col * STEP, y=row, w=width, h=height, title=title, detail=detail,
                               kind=kind)

    def arrow(self, a, b, label=None, elbow=False):
        self.arrows.append((a, b, label, elbow))

    def frame(self, keys, label):
        self.frames.append((keys, label))

    def loop(self, keys, label):
        """A repeated block: dashed frame plus a return arrow from the last box to the first."""
        self.frames.append((keys, None))
        self.loops.append((keys, label))

    def note(self, col, row, text):
        self.notes.append((col * STEP, row, text))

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
        legend_width = sum(0.9 + 0.12 * len(KINDS[k][1]) for k in used)
        self.legend_rows = 1 + int(legend_width > (x1 - x0 - 0.6))
        y0 -= 0.5 + 0.5 * self.legend_rows + 0.75 * bool(self.loops)            # legend, loop arcs
        y1 += 0.45 * any(label for _, label in self.frames)
        header = 1.15
        fig = plt.figure(figsize=((x1 - x0) * UNIT, (y1 - y0) * UNIT + header), facecolor=SURFACE)
        top = 1 - header / fig.get_figheight()
        ax = fig.add_axes((0, 0, 1, top))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.axis("off")
        fig.text(0.01, 1 - 0.28 / fig.get_figheight(), self.title, ha="left", va="top",
                 fontsize=13, fontweight="bold", color=TEXT)
        fig.text(0.01, 1 - 0.68 / fig.get_figheight(), self.subtitle, ha="left", va="top",
                 fontsize=9.5, color=TEXT_2)

        for keys, label in self.frames:
            fx0, fy0, fx1, fy1 = self.bounds(keys, pad=0.3 if label else 0.12)
            ax.add_patch(FancyBboxPatch((fx0, fy0), fx1 - fx0, fy1 - fy0,
                                        boxstyle="round,pad=0,rounding_size=0.15", fill=False,
                                        edgecolor=TEXT_2, linestyle=(0, (4, 3)), linewidth=1.0))
            if label:
                ax.text(fx0 + 0.1, fy1 + 0.08, label, ha="left", va="bottom", fontsize=8.5,
                        color=TEXT_2, style="italic")

        for a, b, label, elbow in self.arrows:
            self.draw_arrow(ax, a, b, label, elbow)

        for keys, label in self.loops:
            fy0 = self.bounds(keys, pad=0.3)[1]
            (sx, sy), (ex, ey) = self.edge_point(keys[-1], "bottom"), self.edge_point(keys[0], "bottom")
            low = fy0 - 0.4
            ax.plot([sx, sx, ex], [sy, low, low], color=MAGENTA, linewidth=1.6, solid_capstyle="round")
            ax.annotate("", xy=(ex, ey), xytext=(ex, low),
                        arrowprops=dict(arrowstyle="-|>", color=MAGENTA, linewidth=1.6,
                                        shrinkA=0, shrinkB=0, mutation_scale=12))
            ax.text((sx + ex) / 2, low - 0.08, label, ha="center", va="top", fontsize=8.5,
                    color=TEXT, fontweight="bold")

        for b in self.boxes.values():
            color = KINDS[b["kind"]][0]
            ax.add_patch(FancyBboxPatch((b["x"] - b["w"] / 2, b["y"] - b["h"] / 2), b["w"], b["h"],
                                        boxstyle="round,pad=0,rounding_size=0.12",
                                        facecolor=tint(color), edgecolor=color, linewidth=1.4,
                                        zorder=3))
            top_y = b["y"] + b["h"] / 2
            ax.text(b["x"], top_y - 0.14, b["title"], ha="center", va="top", fontsize=9,
                    fontweight="bold", color=TEXT, zorder=4)
            if b["detail"]:
                ax.text(b["x"], top_y - 0.47, b["detail"], ha="center", va="top", fontsize=7.6,
                        color=TEXT, linespacing=1.25, zorder=4)

        for x, y, text in self.notes:
            ax.text(x, y, text, ha="center", va="center", fontsize=8.5, color=TEXT_2, style="italic")

        used = [k for k in KINDS if any(b["kind"] == k for b in self.boxes.values())]
        lx, ly = x0 + 0.3, y0 + 0.4 + self.legend_rows * 0.5 - 0.5
        for kind in used:
            color, label = KINDS[kind]
            width = 0.9 + 0.12 * len(label)
            if lx + width > x1:
                lx, ly = x0 + 0.3, ly - 0.5
            ax.add_patch(FancyBboxPatch((lx, ly - 0.15), 0.45, 0.3, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=tint(color), edgecolor=color, linewidth=1.2))
            ax.text(lx + 0.6, ly, label, ha="left", va="center", fontsize=8.5, color=TEXT)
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


SUBTITLE = "Process flow of run.py. Box color = step type; a dashed frame with a return arrow repeats."


def chart_01():
    c = Chart("01  Graph structure and baseline fit: process", SUBTITLE + " No ground truth is used.")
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
    return c


def chart_02():
    c = Chart("02  Outlier ensemble: process", SUBTITLE + " No solver runs.")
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
    return c


def chart_03():
    c = Chart("03  Weight sweep: process", SUBTITLE + " Run once per setting, in-process, 5 s.")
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
    return c


def chart_04():
    c = Chart("04  Recycling ablation: process", SUBTITLE + " In-process, 5 s, all B-D instances.")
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
    return c


def chart_05():
    c = Chart("05  Milestone 2 benchmark: process", SUBTITLE + " Both steps run exactly as graded.")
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
    return c


def chart_06():
    c = Chart("06  Fold strain: process", SUBTITLE)
    c.box("inst", 0, 1.6, "B_1, C_1, D_1", "", "data")
    c.box("sol", 1, 2.8, "trusted_mds_lm, 20 s", "course runner", "solve")
    c.box("det", 1, 0.4, "Graph detectors", "trusted edge:\nensemble score < 0.3", "score")
    c.box("res", 2, 1.6, "Residuals on trusted edges", "r = ||xi - xj|| - d", "measure", width=3.3)
    c.box("str", 3, 1.6, "Node strain", "share of a node's trusted\nedges with |r| > delta", "measure")
    c.box("f", 4, 1.6, "strain-<inst>-20s.png", "strain.csv, positions .npy", "file", width=3.3)
    c.arrow("inst", "sol"); c.arrow("inst", "det"); c.arrow("sol", "res", "positions x")
    c.arrow("det", "res"); c.arrow("res", "str"); c.arrow("str", "f")
    return c


def chart_07():
    c = Chart("07  Type A optimality: process", SUBTITLE + " Squared loss, as the handout specifies for A.")
    c.box("inst", 0, 2.0, "A_1, A_2, A_3", "1% noise, no wrong distances", "data")
    c.box("ours", 1, 3.9, "Ours", "trusted_mds_lm, 5 s", "solve")
    c.box("rnd", 1, 2.0, "300 random starts", "uniform in the box", "data")
    c.box("lm", 2, 2.0, "LM, 0.3 s each", "official objective", "solve")
    c.box("noise", 1, 0.1, "Noise reference", "0.5 mean((0.01 d)^2)\nx (m - 2 free) / m", "measure")
    c.box("cmp", 3, 2.0, "Compare", "best of 300 vs ours; share\nreaching ours; gradient at ours", "measure", width=3.3)
    c.box("f", 4, 2.0, "random-restarts.png", "summary.csv,\nrandom-starts.csv", "file")
    c.arrow("inst", "ours"); c.arrow("inst", "rnd"); c.arrow("inst", "noise"); c.arrow("rnd", "lm")
    c.arrow("ours", "cmp"); c.arrow("lm", "cmp"); c.arrow("noise", "cmp"); c.arrow("cmp", "f")
    return c


def chart_08():
    c = Chart("08  Edge pruning: process", SUBTITLE + " In-process, 5 s, all B-D instances, no trusted start.")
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
    return c


CHARTS = {"01-graph-structure": chart_01, "02-outlier-ensemble": chart_02, "03-weight-sweep": chart_03,
          "04-recycling-ablation": chart_04, "05-milestone2-benchmark": chart_05,
          "06-fold-strain": chart_06, "07-a-optimality": chart_07, "08-edge-pruning": chart_08}


def main(selected):
    for name, build in CHARTS.items():
        if selected and name[:2] not in selected:
            continue
        path = ROOT / "results" / name / "figures" / "process.png"
        build().draw(path)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main(sys.argv[1:])
