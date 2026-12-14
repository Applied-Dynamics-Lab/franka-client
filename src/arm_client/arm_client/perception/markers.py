"""Markers: AprilTag detection (official AprilTag 3 library) and marker poses.

- `AprilTagStage` (``markers``): ids and corners, in OpenCV's convention.
- `MarkerPoseStage` (``marker_poses``): each marker's pose in the camera frame.

Library choice and its two conventions (corner order, half-pixel origin): DETECTOR_PLAN.md §1.2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .frames import Frame

# apriltag's "lb-rb-rt-lt" corners → OpenCV order TL, TR, BR, BL (as the tag appears in the image)
_TO_OPENCV_ORDER = [1, 0, 3, 2]


def marker_object_points(size: float) -> NDArray:
    """`(4, 3)` corners of a square marker of edge `size` [m] in its own frame, TL, TR, BR, BL
    (x right, y up, z out of the marker), the order `cv2.SOLVEPNP_IPPE_SQUARE` expects."""
    s = size / 2
    return np.array([[-s, s, 0.0], [s, s, 0.0], [s, -s, 0.0], [-s, -s, 0.0]])


@dataclass(frozen=True)
class Marker:
    """A detected marker.

    Attributes:
        id: marker id.
        corners: `(4, 2)` [px], TL, TR, BR, BL, (0, 0) = centre of the top-left pixel (OpenCV).
        margin: decision margin (higher = more certain).
    """

    id: int
    corners: NDArray
    margin: float = 0.0


class AprilTagStage:
    """Pipeline stage: AprilTags in the frame → list of `Marker`, sorted by id.

    Args:
        family: tag family (``tag36h11``).
        decimate: quad detection on an image this many times smaller (faster, shorter range).
        threads, blur, refine_edges: AprilTag detector settings.
        min_margin: detections with a lower decision margin are dropped.
    """

    requires = None
    provides = "markers"

    def __init__(self, family: str = "tag36h11", decimate: float = 2.0, threads: int = 4, blur: float = 0.0,
                 refine_edges: bool = True, min_margin: float = 0.0):
        import apriltag

        try:
            self._detector = apriltag.apriltag(family, threads=int(threads), decimate=float(decimate),
                                               blur=float(blur), refine_edges=bool(refine_edges))
        except Exception as e:  # the wrapper raises a bare RuntimeError for an unknown family
            raise ValueError(f"apriltags: cannot make a {family!r} detector: {e}") from e
        self.min_margin = min_margin

    def __call__(self, frame: Frame, upstream=None) -> list[Marker]:
        gray = np.ascontiguousarray(frame.gray())
        markers = [
            Marker(id=int(d["id"]), corners=d["lb-rb-rt-lt"][_TO_OPENCV_ORDER] - 0.5, margin=float(d["margin"]))
            for d in self._detector.detect(gray)
            if d["margin"] >= self.min_margin
        ]
        return sorted(markers, key=lambda m: m.id)
