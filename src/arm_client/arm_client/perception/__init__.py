"""Camera input for the client: frames from a RealSense on USB or from ROS topics, processed here.

- `Frame`, `Intrinsics`: an image with its intrinsics and capture stamp (no ROS).
- `RealSenseSource` (``usb``), `RosImageSource` (``ros``): where frames come from.
- `Camera`: a source + a detector on a worker thread; latest result, its age, timing stats.
- `Detector`: what the camera runs on each frame (any ``frame -> result`` callable).
- `CameraConfig`, `make_source`: ``configs/perception/camera.yaml``.
- `make_detector`: the stage pipeline of ``configs/perception/detector.yaml`` (AprilTags → marker poses; on request → block, ChArUco).
"""

from .block import BlockEstimate, BlockTracker
from .camera import Camera, CameraSample, CameraStats
from .config import CameraConfig, RosSourceConfig, UsbSourceConfig, make_source
from .detection import Detector, Pipeline, Stage, make_detector
from .frames import Frame, Intrinsics
from .markers import AprilTagStage, Marker, MarkerPose, MarkerPoseStage
from .sources import FrameSource, RealSenseSource, RosImageSource

__all__ = [
    "AprilTagStage",
    "BlockEstimate",
    "BlockTracker",
    "Camera",
    "CameraConfig",
    "CameraSample",
    "CameraStats",
    "Detector",
    "Frame",
    "FrameSource",
    "Intrinsics",
    "Marker",
    "MarkerPose",
    "MarkerPoseStage",
    "Pipeline",
    "RealSenseSource",
    "RosImageSource",
    "RosSourceConfig",
    "Stage",
    "UsbSourceConfig",
    "make_detector",
    "make_source",
]
