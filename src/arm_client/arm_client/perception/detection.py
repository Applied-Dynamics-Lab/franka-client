"""Detectors: what `Camera` runs on each frame.

A `Detector` is any callable ``detector(frame) -> result`` (a function, a lambda, a class with
``__call__``). `Pipeline` is the detector built from stages: each stage reads the frame or one
feature an earlier stage provides, and writes one named feature (``markers`` → ``marker_poses``;
``board`` on the calibration branch). `make_detector` builds it from
``configs/perception/detector.yaml``. See DETECTOR_PLAN.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, TypeVar, runtime_checkable

from .frames import Frame

R_co = TypeVar("R_co", covariant=True)


def default_detector_path() -> Path:
    from arm_client import CONFIG_DIR

    return CONFIG_DIR / "perception" / "detector.yaml"


@runtime_checkable
class Detector(Protocol[R_co]):
    """Anything called on a frame that returns a result (`CameraSample.result`)."""

    def __call__(self, frame: Frame) -> R_co: ...


class Stage(Protocol):
    """One step of a `Pipeline`.

    Attributes:
        requires: the feature it reads (provided by an earlier stage); None: only the frame.
        provides: the name of the feature it writes.
    """

    requires: str | None
    provides: str

    def __call__(self, frame: Frame, upstream: Any) -> Any:
        """`upstream` is the feature named by `requires` (None if `requires` is None)."""


class Pipeline:
    """Stages run in list order on each frame; returns every stage's output by feature name.

    Stages form a tree: each reads the frame or a feature an earlier stage provides, so a branch
    (e.g. calibration) reads the frame next to the tracking stages. Checked when built.
    """

    def __init__(self, stages: Sequence[Stage]):
        if not stages:
            raise ValueError("a pipeline needs at least one stage")
        provided: set[str] = set()
        for stage in stages:
            if stage.requires is not None and stage.requires not in provided:
                raise ValueError(
                    f"stage {stage.provides!r} requires {stage.requires!r}, not provided by an earlier stage"
                )
            if stage.provides in provided:
                raise ValueError(f"two stages provide {stage.provides!r}")
            provided.add(stage.provides)
        self.stages = tuple(stages)

    def __call__(self, frame: Frame) -> dict[str, Any]:
        features: dict[str, Any] = {}
        for stage in self.stages:
            upstream = None if stage.requires is None else features[stage.requires]
            features[stage.provides] = stage(frame, upstream)
        return features
