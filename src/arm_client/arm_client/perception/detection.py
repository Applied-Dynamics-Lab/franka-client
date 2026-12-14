"""Detectors: what `Camera` runs on each frame.

A `Detector` is any callable ``detector(frame) -> result`` (a function, a lambda, a class with
``__call__``). `Pipeline` is the detector built from stages: each stage reads the frame or one
feature an earlier stage provides, and writes one named feature (``markers`` → ``marker_poses``;
``board`` on the calibration branch). `make_detector` builds it from
``configs/perception/detector.yaml``. See DETECTOR_PLAN.md.
"""

from __future__ import annotations

from typing import Protocol, TypeVar, runtime_checkable

from .frames import Frame

R_co = TypeVar("R_co", covariant=True)


@runtime_checkable
class Detector(Protocol[R_co]):
    """Anything called on a frame that returns a result (`CameraSample.result`)."""

    def __call__(self, frame: Frame) -> R_co: ...
