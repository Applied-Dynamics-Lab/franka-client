"""Camera input for the client: frames from a RealSense on USB or from ROS topics, processed here.

- `Frame`, `Intrinsics`: an image with its intrinsics and capture stamp (no ROS).
- `RealSenseSource` (``usb``), `RosImageSource` (``ros``): where frames come from.
- `Camera`: a source + a detector on a worker thread; latest result, its age, timing stats.
- `Detector`: what the camera runs on each frame (any ``frame -> result`` callable).
- `CameraConfig`, `make_source`: ``configs/perception/camera.yaml``.
"""

from .camera import Camera, CameraSample, CameraStats
from .config import CameraConfig, RosSourceConfig, UsbSourceConfig, make_source
from .detection import Detector, Pipeline, Stage
from .frames import Frame, Intrinsics
from .sources import FrameSource, RealSenseSource, RosImageSource

__all__ = [
    "Camera",
    "CameraConfig",
    "CameraSample",
    "CameraStats",
    "Detector",
    "Frame",
    "FrameSource",
    "Intrinsics",
    "Pipeline",
    "RealSenseSource",
    "RosImageSource",
    "RosSourceConfig",
    "Stage",
    "UsbSourceConfig",
    "make_source",
]
