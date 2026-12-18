"""`TargetTask`: the env driven from outside, for policies whose code lives elsewhere.

The caller (e.g. adl-python's pivot deploy script, which owns ``pivot_core``) builds the policy's
observation from the raw measurements and turns its action into a fingertip target and a
feedforward force; the env does the robot side (rate, state, safety, logging). Everything is in
the robot's base frame and SI units; conversions to a sim frame are the caller's.

Action (a dict, or an array):
    ``target`` `(3,)` fingertip target [m]; ``force`` `(3,)` feedforward force the robot applies
    at the fingertip [N] (optional, zero when absent). An array is ``target`` `(3,)` or
    ``target + force`` `(6,)`.

Observation (a dict of arrays, the arm right after the step's tick):
    ``robot_q``, ``robot_qd`` `(7,)` joint positions [rad] and velocities [rad/s];
    ``fingertip`` `(3,)` fingertip centre [m];
    ``flange_wrench`` `(6,)` force [N] and moment [N m] the contact applies to the hand, about the
    flange, in the flange frame, minus the tare (`FR3Env.tare`);
    ``state_stamp`` robot state time [s]; ``target`` `(3,)`, ``force`` `(3,)` what was sent last;
    ``t`` episode time [s];
    with a camera: ``block_visible`` (1.0 when the latest frame showed the block),
    ``block_pos`` `(3,)` centre [m], ``block_R`` `(3, 3)` orientation (columns = block axes),
    ``block_quat`` `(4,)` ``(qx, qy, qz, qw)``, ``block_stamp`` capture time of the held estimate
    [s] (host clock; differences between frames are capture intervals), ``block_age`` [s],
    ``tilt`` [rad], ``slip`` [m]. All NaN until the block has been seen once.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from ..state import Snapshot, raw_observation
from ..task import Q_READY, Command, Task

_NAN3 = np.full(3, np.nan)


def _box(*shape: int) -> gym.spaces.Box:
    return gym.spaces.Box(-np.inf, np.inf, shape=shape, dtype=np.float64)


class TargetTask(Task):
    """Passthrough: the action is the fingertip target (+ force), the observation the measurements.

    Args:
        rate: step rate [Hz].
        episode_time: episode length [s] (truncation); end earlier with `FR3Env.end_episode`.
        start_q: joint configuration of `FR3Env.move_to_start`.
        observes_block: the caller's policy uses the block (camera required, staleness aborts).
        sends_force: publish the feedforward force (``osc_controller`` ``feedforward.wrench: true``).
    """

    def __init__(
        self,
        rate: float = 50.0,
        episode_time: float = 8.0,
        start_q=Q_READY,
        observes_block: bool = False,
        sends_force: bool = True,
    ) -> None:
        self.rate = rate
        self.episode_time = episode_time
        self.start_q = tuple(float(v) for v in start_q)
        self.observes_block = observes_block
        self.sends_force = sends_force
        self.action_space = gym.spaces.Dict({"target": _box(3), "force": _box(3)})
        spaces = {
            "robot_q": _box(7),
            "robot_qd": _box(7),
            "fingertip": _box(3),
            "flange_wrench": _box(6),
            "state_stamp": _box(),
            "target": _box(3),
            "force": _box(3),
            "t": _box(),
        }
        if observes_block:
            spaces.update(
                {
                    "block_visible": _box(),
                    "block_pos": _box(3),
                    "block_R": _box(3, 3),
                    "block_quat": _box(4),
                    "block_stamp": _box(),
                    "block_age": _box(),
                    "tilt": _box(),
                    "slip": _box(),
                }
            )
        self.observation_space = gym.spaces.Dict(spaces)
        self._force = np.zeros(3)

    @staticmethod
    def split_action(action) -> tuple[NDArray, NDArray]:
        """`(target, force)` from a dict or a `(3,)` / `(6,)` array."""
        if isinstance(action, dict):
            target = np.asarray(action["target"], dtype=float)
            force = np.asarray(action.get("force", np.zeros(3)), dtype=float)
        else:
            a = np.asarray(action, dtype=float).ravel()
            if a.shape not in ((3,), (6,)):
                raise ValueError(f"TargetTask action: (3,) target or (6,) target + force, got shape {a.shape}")
            target, force = a[:3], (a[3:] if a.size == 6 else np.zeros(3))
        return target, force

    def reset(self, snapshot: Snapshot, options: dict | None = None) -> NDArray:
        self._force = np.zeros(3)
        return snapshot.fingertip.copy()

    def target(self, action, snapshot: Snapshot, target: NDArray, t: float) -> Command:
        new_target, force = self.split_action(action)
        self._force = force if self.sends_force else np.zeros(3)
        return Command(new_target, self._force if self.sends_force else None)

    def observe(self, snapshot: Snapshot, target: NDArray, t: float) -> dict[str, Any]:
        raw = raw_observation(snapshot)
        obs: dict[str, Any] = {
            "robot_q": raw["robot_q"],
            "robot_qd": raw["robot_qd"],
            "fingertip": raw["fingertip"],
            "flange_wrench": raw["flange_wrench"],
            "state_stamp": snapshot.stamp,
            "target": np.asarray(target, dtype=float).copy(),
            "force": self._force.copy(),
            "t": t,
        }
        if self.observes_block:
            block = snapshot.block
            if block is None:
                obs.update(
                    {
                        "block_visible": 0.0,
                        "block_pos": _NAN3.copy(),
                        "block_R": np.full((3, 3), np.nan),
                        "block_quat": np.full(4, np.nan),
                        "block_stamp": np.nan,
                        "block_age": np.nan,
                        "tilt": np.nan,
                        "slip": np.nan,
                    }
                )
            else:
                obs.update(
                    {
                        "block_visible": float(block.visible),
                        "block_pos": block.block_pos,
                        "block_R": block.R,
                        "block_quat": block.block_quat,
                        "block_stamp": block.stamp,
                        "block_age": block.age,
                        "tilt": block.tilt,
                        "slip": block.slip,
                    }
                )
        return obs
