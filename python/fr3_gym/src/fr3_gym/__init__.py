"""Gym-style environment of the real Franka FR3, for running sim-trained policies (sim2real).

`FR3Env` owns the robot, the fixed-rate loop, safety and logging; a `Task` maps the arm's state
to the policy's observation and the action to a fingertip target. See SIM2REAL_PLAN.md.
"""

from .clock import FixedRateClock
from .env import EpisodeAborted, FR3Env
from .safety import SafetyLimits, SafetyMonitor
from .state import Snapshot, snapshot_from_state
from .task import Q_READY, Task

__all__ = [
    "EpisodeAborted",
    "FR3Env",
    "FixedRateClock",
    "Q_READY",
    "SafetyLimits",
    "SafetyMonitor",
    "Snapshot",
    "Task",
    "snapshot_from_state",
]
