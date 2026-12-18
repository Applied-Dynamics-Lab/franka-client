"""Camera input for the client: frames from a RealSense on USB or from ROS topics, processed here.

- `Frame`, `Intrinsics`: an image with its intrinsics and capture stamp (no ROS).
- `RealSenseSource` (``usb``), `RosImageSource` (``ros``): where frames come from.
- `Camera`: a source + a detector on a worker thread; latest result, its age, timing stats.
- `CameraConfig`, `make_camera`: ``configs/perception/camera.yaml``.
- `TagDetector` (family is a setting), `BlockTracker`: frame → `BlockEstimate` (block pose in the
  base frame, contact_lab's tilt, pivot-edge y), ``configs/perception/block.yaml``.
- `CameraExtrinsics`: ``configs/perception/extrinsics.yaml`` (`calibration` writes it).
"""

from .block import BlockEstimate, BlockGeometry, BlockTracker, BlockTrackerConfig, TagMount
from .camera import Camera, CameraSample, CameraStats
from .config import CameraConfig, RosSourceConfig, UsbSourceConfig, make_block_camera, make_camera, make_source
from .frames import Frame, Intrinsics
from .geometry import CameraExtrinsics
from .sources import FrameSource, RealSenseSource, RosImageSource
from .tags import TagDetection, TagDetector, tag_dictionary

__all__ = [
    "BlockEstimate",
    "BlockGeometry",
    "BlockTracker",
    "BlockTrackerConfig",
    "Camera",
    "CameraConfig",
    "CameraExtrinsics",
    "CameraSample",
    "CameraStats",
    "Frame",
    "FrameSource",
    "Intrinsics",
    "RealSenseSource",
    "RosImageSource",
    "RosSourceConfig",
    "TagDetection",
    "TagDetector",
    "TagMount",
    "UsbSourceConfig",
    "make_block_camera",
    "make_camera",
    "make_source",
    "tag_dictionary",
]
