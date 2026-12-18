"""Gym-style environment of the real Franka FR3, for running sim-trained policies (sim2real).

`FR3Env` owns the robot, the fixed-rate loop, safety and logging; a `Task` maps the arm's state
to the policy's observation and the action to a fingertip target (and feedforward force).
`TargetTask` passes both through, for policy code that lives elsewhere (adl-python). Interface:
README.md; plan: SIM2REAL_PLAN.md.
"""

from .block import BlockObservation, BlockReader
from .clock import FixedRateClock
from .env import EpisodeAborted, FR3Env
from .safety import SafetyLimits, SafetyMonitor
from .state import Snapshot, raw_observation, snapshot_from_state
from .task import Q_READY, Command, Task
from .tasks import TargetTask

__all__ = [
    "BlockObservation",
    "BlockReader",
    "Command",
    "EpisodeAborted",
    "FR3Env",
    "FixedRateClock",
    "Q_READY",
    "SafetyLimits",
    "SafetyMonitor",
    "Snapshot",
    "Task",
    "TargetTask",
    "raw_observation",
    "snapshot_from_state",
]
