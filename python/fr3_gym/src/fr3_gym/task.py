"""What a task plugs into `FR3Env`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from .state import Snapshot

# contact_lab's Q_READY (sim_envs.newton.fr3): the sim's home and null-space posture
Q_READY = (0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4)


class Task(ABC):
    """A task on the real arm: from a `Snapshot` to the policy's observation, from an action to a fingertip target.

    The env owns the robot, the clock, safety and logging; the task owns everything specific
    (observation, action mapping, episode end). The fingertip orientation is held by the env.

    Attributes:
        rate: policy rate [Hz].
        episode_time: episode length [s]; the episode is truncated after it.
        start_q: `(7,)` joint configuration the env moves to before an episode.
        observes_block: the policy observes the block (``snapshot.block``): the env then needs a
            camera, waits for the block at reset, and aborts when its estimate gets too old
            (``SafetyLimits.max_block_age``). Without it, a camera given to the env is only logged.
        observation_space, action_space: as in gymnasium.
    """

    rate: float = 50.0
    episode_time: float = 8.0
    start_q: tuple[float, ...] = Q_READY
    observes_block: bool = False
    observation_space: gym.Space
    action_space: gym.Space

    @abstractmethod
    def reset(self, snapshot: Snapshot, options: dict | None = None) -> NDArray:
        """Start an episode from the arm at rest at `start_q`, held by the controller.

        With a camera, ``snapshot.block`` is the block at rest (``slip`` 0: its edge is the
        reference), e.g. to measure the manipulation point.

        Returns:
            `(3,)` the initial fingertip target.
        """

    @abstractmethod
    def target(self, action, snapshot: Snapshot, target: NDArray, t: float) -> NDArray:
        """`(3,)` the next fingertip target (base frame), from the action and the current target."""

    @abstractmethod
    def observe(self, snapshot: Snapshot, target: NDArray, t: float) -> Any:
        """The policy's observation."""

    def terminated(self, snapshot: Snapshot, t: float) -> bool:
        """True when the episode has failed or succeeded (beyond the env's safety checks)."""
        return False

    def info(self, snapshot: Snapshot, target: NDArray, t: float) -> dict[str, Any]:
        """Values about the target sent at time `t` (e.g. a programme phase); logged on the ``action`` stream and in ``info``."""
        return {}
