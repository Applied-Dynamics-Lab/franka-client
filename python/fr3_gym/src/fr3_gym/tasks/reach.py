"""Go-to-pose (stage 1): the fingertip follows contact_lab's reach programme in free space.

Port of ``contact_lab.tasks.reach`` (``ReachConfig``, ``reach_programme``,
``ReachProgramme.target``): small target **steps** then smooth minimum-jerk **moves**, out and back
along x, y and z, from the fingertip's position at reset. contact_lab imports Newton at module
level, so it cannot be imported here; ``tests/test_reach.py`` checks this port against it when it
is importable. Replace by an import once contact_lab has a Newton-free module.

The programme is open loop: the action is ignored (``action_space`` is empty). The ``action``
stream gets ``phase`` (segment index of the target sent) next to ``target``, as in a sim
recording, so ``reach_test.py --compare`` reads both.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from ..state import Snapshot
from ..task import Q_READY, Task


@dataclass(frozen=True)
class ReachConfig:
    """contact_lab's ``ReachConfig`` defaults [m, s, Hz]."""

    control_rate: float = 100.0
    step_size: float = 0.01
    move_size: float = 0.10
    move_time: float = 1.5
    dwell: float = 1.0


@dataclass(frozen=True)
class Segment:
    kind: str  # "step" or "move"
    offset: tuple[float, float, float]
    travel: float
    dwell: float

    @property
    def duration(self) -> float:
        return self.travel + self.dwell


def reach_programme(config: ReachConfig) -> list[Segment]:
    """A step out and back along x, y and z, then a smooth move out and back along each. Ends where it started."""
    segments = []
    axes = np.eye(3)
    for axis in axes:
        for sign in (1.0, -1.0):
            segments.append(Segment("step", tuple(sign * config.step_size * axis), 0.0, config.dwell))
    for axis in axes:
        for sign in (1.0, -1.0):
            segments.append(Segment("move", tuple(sign * config.move_size * axis), config.move_time, config.dwell))
    return segments


def _min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s**3 * (10.0 - 15.0 * s + 6.0 * s * s)


def programme_target(segments: list[Segment], start: NDArray, t: float) -> tuple[NDArray, int]:
    """`(target, segment index)` at time `t` into the programme; index ``len(segments)`` once done."""
    ends = np.cumsum([s.duration for s in segments])
    index = int(np.searchsorted(ends, t + 1e-9, side="right"))  # a boundary belongs to the next segment
    if index >= len(segments):
        return start + np.sum([s.offset for s in segments], axis=0), len(segments)
    base = start + np.sum([s.offset for s in segments[:index]], axis=0) if index else start.copy()
    segment = segments[index]
    into = t - (ends[index - 1] if index else 0.0)
    fraction = 1.0 if segment.travel == 0.0 else _min_jerk(into / segment.travel)
    return base + fraction * np.asarray(segment.offset), index


class ReachTask(Task):
    """The reach programme on the real arm.

    Args:
        config: the programme.
        start_q: configuration to start from (the sim starts at ``Q_READY``).
        segments: the programme; ``reach_programme(config)`` if None.
        tail: time kept after the programme ends [s] (0: ends with it, as in the sim).
    """

    def __init__(
        self,
        config: ReachConfig | None = None,
        start_q=Q_READY,
        segments: list[Segment] | None = None,
        tail: float = 0.0,
    ) -> None:
        self.config = config or ReachConfig()
        self.segments = segments if segments is not None else reach_programme(self.config)
        self.rate = self.config.control_rate
        self.start_q = tuple(start_q)
        self.episode_time = float(sum(s.duration for s in self.segments)) + tail
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float64)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(0,), dtype=np.float64)
        self.start = np.zeros(3)

    def reset(self, snapshot: Snapshot, options: dict | None = None) -> NDArray:
        self.start = snapshot.fingertip.copy()
        return self.start.copy()

    def target(self, action, snapshot: Snapshot, target: NDArray, t: float) -> NDArray:
        return programme_target(self.segments, self.start, t)[0]

    def observe(self, snapshot: Snapshot, target: NDArray, t: float) -> NDArray:
        return snapshot.fingertip.copy()

    def info(self, snapshot: Snapshot, target: NDArray, t: float) -> dict:
        return {"phase": programme_target(self.segments, self.start, t)[1]}
