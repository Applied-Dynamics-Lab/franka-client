"""Camera input for the client: frames from a RealSense on USB or from ROS topics, processed here.

- `Frame`, `Intrinsics`: an image with its intrinsics and capture stamp (no ROS).
- `RealSenseSource` (``usb``), `RosImageSource` (``ros``): where frames come from.
- `Camera`: a source + a detector on a worker thread; latest result, its age, timing stats.
- `CameraConfig`, `make_source`: ``configs/perception/camera.yaml``.
"""

from .camera import Camera, CameraSample, CameraStats
from .config import CameraConfig, RosSourceConfig, UsbSourceConfig, make_source
from .frames import Frame, Intrinsics
from .sources import FrameSource, RealSenseSource, RosImageSource

__all__ = [
    "Camera",
    "CameraConfig",
    "CameraSample",
    "CameraStats",
    "Frame",
    "FrameSource",
    "Intrinsics",
    "RealSenseSource",
    "RosImageSource",
    "RosSourceConfig",
    "UsbSourceConfig",
    "make_source",
]
