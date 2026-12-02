"""Record selected iterates and save them independently of a solver."""

import math
from pathlib import Path
from typing import NamedTuple

import numpy as np


class LiftingFrame(NamedTuple):
    positions: np.ndarray
    elapsed_s: float
    stage: str
    attempt: int


def checked_time(elapsed_s, previous=None):
    elapsed_s = float(elapsed_s)
    if not math.isfinite(elapsed_s) or elapsed_s < 0:
        raise ValueError("elapsed time must be finite and nonnegative")
    if previous is not None and elapsed_s < previous:
        raise ValueError("elapsed time must be nondecreasing")
    return elapsed_s


def copy_snapshot(positions):
    snapshot = np.array(positions, dtype=float, copy=True)
    if snapshot.ndim != 2 or not snapshot.size or not np.isfinite(snapshot).all():
        raise ValueError("positions must be a nonempty finite two-dimensional array")
    return snapshot


class Trace:
    def __init__(self, instance, label="Optimization trace"):
        self.instance = Path(instance).name
        self.label = str(label)
        self.positions = []
        self.iterations = []
        self.elapsed_s = []
        self.stages = []
        self.lifting = []

    def record(self, positions, *, iteration, elapsed_s, stage="Recorded iterate"):
        """Copy a selected iterate so subsequent in-place updates are safe."""
        if not isinstance(iteration, (int, np.integer)) or iteration < 0:
            raise ValueError("iteration must be a nonnegative integer")
        if self.iterations and iteration <= self.iterations[-1]:
            raise ValueError("iterations must increase")
        elapsed_s = checked_time(elapsed_s, self.elapsed_s[-1] if self.elapsed_s else None)
        snapshot = copy_snapshot(positions)
        if self.positions and snapshot.shape != self.positions[0].shape:
            raise ValueError("all snapshots must have the same shape")
        if self.lifting and len(snapshot) != len(self.lifting[0].positions):
            raise ValueError("both tracks must have the same nodes")
        self.positions.append(snapshot)
        self.iterations.append(int(iteration))
        self.elapsed_s.append(elapsed_s)
        self.stages.append(str(stage) or "Recorded iterate")

    __call__ = record
    record_stage = record

    def wants_stage(self, stage):
        """Preserve stage changes between the usual sparse snapshots."""
        stage = str(stage) or "Recorded iterate"
        return bool(self.stages and stage.partition(" mu=")[0] != self.stages[-1].partition(" mu=")[0])

    def record_lifting(self, positions, *, elapsed_s, stage, attempt):
        """Keep 3D trials and 2D recovery candidates in a separate track."""
        snapshot = copy_snapshot(positions)
        if snapshot.shape[1] not in (2, 3):
            raise ValueError("lifting frames need 2D or 3D coordinates")
        if not isinstance(attempt, (int, np.integer)) or attempt < 1:
            raise ValueError("lifting attempt must be a positive integer")
        previous = self.lifting[-1] if self.lifting else None
        elapsed_s = checked_time(elapsed_s, previous.elapsed_s if previous else None)
        if ((self.positions and len(snapshot) != len(self.positions[0]))
                or (previous and len(snapshot) != len(previous.positions))):
            raise ValueError("both tracks must have the same nodes")
        self.lifting.append(LiftingFrame(snapshot, elapsed_s, str(stage), int(attempt)))

    def save(self, path):
        """Write the label, instance filename, and snapshots to a new NPZ file."""
        if not self.positions:
            raise ValueError("record at least one snapshot before saving")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {}
        if self.lifting:
            dimensions = [frame.positions.shape[1] for frame in self.lifting]
            positions = [np.pad(frame.positions, ((0, 0), (0, 3 - q)))
                         for frame, q in zip(self.lifting, dimensions, strict=True)]
            extra = dict(lifting_positions=np.stack(positions), lifting_dimensions=dimensions,
                         lifting_elapsed_s=[frame.elapsed_s for frame in self.lifting],
                         lifting_stages=[frame.stage for frame in self.lifting],
                         lifting_attempts=[frame.attempt for frame in self.lifting])
        with path.open("xb") as output:
            np.savez_compressed(
                output, instance=self.instance, label=self.label,
                positions=np.stack(self.positions), iterations=self.iterations, elapsed_s=self.elapsed_s,
                stages=self.stages, **extra,
            )

    @classmethod
    def load(cls, path):
        """Load a trace without the solver or course package."""
        with np.load(path, allow_pickle=False) as data:
            trace = cls(data["instance"].item(), data["label"].item())
            positions = data["positions"]
            stages = data["stages"] if "stages" in data else ["Recorded iterate"] * len(positions)
            for x, iteration, elapsed, stage in zip(
                positions, data["iterations"], data["elapsed_s"], stages, strict=True,
            ):
                trace.record(x, iteration=iteration, elapsed_s=elapsed, stage=stage)
            if "lifting_positions" in data:
                for x, q, elapsed, stage, attempt in zip(
                    data["lifting_positions"], data["lifting_dimensions"], data["lifting_elapsed_s"],
                    data["lifting_stages"], data["lifting_attempts"], strict=True,
                ):
                    if not isinstance(q, (int, np.integer)) or q not in (2, 3) or x.ndim != 2 or x.shape[1] != 3:
                        raise ValueError("invalid stored lifting frame dimensions")
                    trace.record_lifting(x[:, :q], elapsed_s=elapsed, stage=stage, attempt=attempt)
        if not trace.positions:
            raise ValueError("the trace has no snapshots")
        return trace
