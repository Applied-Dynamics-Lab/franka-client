"""Camera configuration (``configs/perception/camera.yaml``) and the source it selects."""

from __future__ import annotations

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
    width: int = 640
    height: int = 480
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
    """

    source: str = "usb"
    usb: UsbSourceConfig = field(default_factory=UsbSourceConfig)
    ros: RosSourceConfig = field(default_factory=RosSourceConfig)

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
        )

    @classmethod
    def from_yaml(cls, path: str | Path | None = None, source: str | None = None) -> CameraConfig:
        """Load `path` (default ``configs/perception/camera.yaml``); `source` overrides the file's."""
        path = Path(path) if path is not None else default_config_path()
        with open(path) as f:
            config = cls.from_dict(yaml.safe_load(f))
        if source is not None:
            config = cls(source=source, usb=config.usb, ros=config.ros)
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
