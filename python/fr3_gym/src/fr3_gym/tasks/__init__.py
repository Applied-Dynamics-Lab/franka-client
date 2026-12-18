"""Tasks for `FR3Env`, and the metrics of their runs.

``TASK_METRICS[task](streams, metadata) -> dict``: the metrics of a run of `task` (the run's
``metadata["task"]``), from its logged streams; see ``reach_metrics`` for the convention. fr3_viz
shows them; a task without an entry still gets the generic metrics there.
"""

from .reach import (
    ReachConfig,
    ReachTask,
    Segment,
    approaches,
    moves,
    reach_programme,
    segments_from_dicts,
    segments_to_dicts,
    steps,
)
from .reach_metrics import reach_metrics
from .target import TargetTask

TASK_METRICS = {"reach": reach_metrics}

__all__ = [
    "ReachConfig",
    "ReachTask",
    "Segment",
    "approaches",
    "moves",
    "steps",
    "segments_from_dicts",
    "segments_to_dicts",
    "reach_programme",
    "reach_metrics",
    "TargetTask",
    "TASK_METRICS",
]
