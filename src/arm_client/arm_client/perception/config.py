"""Camera configuration (``configs/perception/camera.yaml``) and the source it selects."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .sources import FrameSource, RealSenseSource, RosImageSource

SOURCES = ("usb", "ros")


def default_config_path() -> Path:
    from arm_client import CONFIG_DIR

    return CONFIG_DIR / "perception" / "camera.yaml"


@dataclass
class UsbSourceConfig:
    """`RealSenseSource` arguments."""

    serial: str | None = None
    width: int = 1280
    height: int = 720
    fps: int = 30
    exposure: float | None = None
    auto_exposure_priority: bool = False


@dataclass
class RosSourceConfig:
    """`RosImageSource` arguments."""

    image_topic: str = "/camera/camera/color/image_raw/compressed"
    info_topic: str = "/camera/camera/color/camera_info"
    compressed: bool = True
    node_name: str = "fr3_camera"


@dataclass
class CameraConfig:
    """Which frame source to use, and the settings of each.

    Attributes:
        source: ``usb`` (RealSense on this computer) or ``ros`` (driver elsewhere, topics).
        usb, ros: settings of each source; only the selected one is used.
        opencv_threads: OpenCV's thread count (process-wide), None leaves it. OpenCV's default
            (one per core) makes tag detection ~10x slower on a many-core PC (32 cores: 22 ms
            vs 2.5 ms with 4 threads at 1280x720).
    """

    source: str = "usb"
    usb: UsbSourceConfig = field(default_factory=UsbSourceConfig)
    ros: RosSourceConfig = field(default_factory=RosSourceConfig)
    opencv_threads: int | None = 4

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError(f"camera source must be one of {SOURCES}, got {self.source!r}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraConfig:
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown camera config keys: {sorted(unknown)}")
        return cls(
            source=data.get("source", "usb"),
            usb=_build(UsbSourceConfig, data.get("usb")),
            ros=_build(RosSourceConfig, data.get("ros")),
            opencv_threads=data.get("opencv_threads", 4),
        )

    @classmethod
    def from_yaml(cls, path: str | Path | None = None, source: str | None = None) -> CameraConfig:
        """Load `path` (default ``configs/perception/camera.yaml``); `source` overrides the file's."""
        path = Path(path) if path is not None else default_config_path()
        with open(path) as f:
            config = cls.from_dict(yaml.safe_load(f))
        if source is not None:
            config = dataclasses.replace(config, source=source)
        return config


def _build(kind, data: dict | None):
    data = dict(data or {})
    unknown = set(data) - {f.name for f in fields(kind)}
    if unknown:
        raise ValueError(f"unknown {kind.__name__} keys: {sorted(unknown)}")
    return kind(**data)


def make_source(config: CameraConfig) -> FrameSource:
    """The `FrameSource` the config selects (not started)."""
    if config.source == "usb":
        return RealSenseSource(**vars(config.usb))
    return RosImageSource(**vars(config.ros))


def make_camera(config: CameraConfig | None = None, detector=None, **camera_kwargs):
    """A `Camera` (not started) on the config's source; applies `opencv_threads`."""
    from .camera import Camera

    config = config or CameraConfig.from_yaml()
    if config.opencv_threads is not None:
        import cv2

        cv2.setNumThreads(int(config.opencv_threads))
    return Camera(make_source(config), detector=detector, **camera_kwargs)


def make_block_camera(
    camera_config: CameraConfig | None = None,
    block_config=None,
    extrinsics=None,
    allow_uncalibrated: bool = False,
    start: bool = True,
    **camera_kwargs,
):
    """A `Camera` running a `BlockTracker`, from ``configs/perception/{camera,block,extrinsics}.yaml``.

    Args:
        camera_config, block_config, extrinsics: override the files (`CameraConfig`,
            `BlockTrackerConfig`, `CameraExtrinsics`).
        allow_uncalibrated: accept extrinsics marked ``calibrated: false`` (preview, tests).
            Block poses from a guessed camera pose are wrong by centimetres: never for a policy.
        start: start the camera.
        camera_kwargs: passed to `Camera` (e.g. ``on_sample=sample_logger(run)``).
    """
    from .block import BlockTracker, BlockTrackerConfig
    from .geometry import CameraExtrinsics

    extrinsics = extrinsics or CameraExtrinsics.from_yaml()
    if not extrinsics.calibrated and not allow_uncalibrated:
        raise RuntimeError(
            "camera extrinsics are not calibrated (configs/perception/extrinsics.yaml): run "
            "experiments/pivot_sim2real/calibrate_camera.py, or pass allow_uncalibrated=True"
        )
    tracker = BlockTracker(block_config or BlockTrackerConfig.from_yaml(), extrinsics.T_base_cam)
    camera = make_camera(camera_config, detector=tracker, **camera_kwargs)
    if start:
        camera.start()
    return camera
