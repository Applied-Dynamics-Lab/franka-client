"""Markers: AprilTag detection (official AprilTag 3 library) and marker poses.

- `AprilTagStage` (``markers``): ids and corners, in OpenCV's convention.
- `MarkerPoseStage` (``marker_poses``): each marker's pose in the camera frame.

Library choice and its two conventions (corner order, half-pixel origin): DETECTOR_PLAN.md §1.2.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .frames import Frame

_log = logging.getLogger(__name__)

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


@dataclass(frozen=True)
class MarkerPose:
    """A marker's pose in the camera frame.

    Attributes:
        id: marker id.
        T_cam_marker: `(4, 4)` marker frame in the camera frame [m] (x right, y up, z out of the marker).
        size: black square edge used [m].
        error: RMS reprojection error of the corners [px].
        ambiguity: reprojection error of the best / the second (flipped) solution, 0..1; near 1 the
            tilt is not observable (small or frontal marker): trust the position, not the orientation.
    """

    id: int
    T_cam_marker: NDArray
    size: float
    error: float
    ambiguity: float


class MarkerPoseStage:
    """Pipeline stage: ``markers`` → list of `MarkerPose`, in marker order (IPPE square PnP).

    Args:
        marker_size: edge [m] of every marker not in `sizes`; None: only the ids in `sizes`.
        sizes: edge [m] per id.
        calibration: `CameraCalibration` (or anything with width, height, K, dist); used when its
            image size matches the frame's, else the frame's intrinsics.
        max_error: poses with a larger reprojection error [px] are dropped (IPPE returns garbage for an
            exactly frontal marker).
    """

    requires = "markers"
    provides = "marker_poses"

    def __init__(self, marker_size: float | None = None, sizes: dict[int, float] | None = None, calibration=None,
                 max_error: float = 3.0):
        self.sizes = {int(k): float(v) for k, v in (sizes or {}).items()}
        self.marker_size = None if marker_size is None else float(marker_size)
        if self.marker_size is None and not self.sizes:
            raise ValueError("marker_poses: give marker_size or sizes (black square edge [m], measured on the print)")
        if any(v <= 0 for v in [*self.sizes.values(), *([self.marker_size] if self.marker_size is not None else [])]):
            raise ValueError("marker_poses: marker sizes must be > 0")
        self.calibration = calibration
        self.max_error = max_error
        self._warned = False

    def _intrinsics(self, frame: Frame) -> tuple[NDArray, NDArray | None]:
        c, intr = self.calibration, frame.intrinsics
        if c is not None and c.K is not None and (c.width, c.height) == (intr.width, intr.height):
            K, dist = c.K, c.dist
        else:
            if c is not None and not self._warned:
                _log.warning("calibration is for %sx%s, frames are %sx%s: using the frame's intrinsics",
                             c.width, c.height, intr.width, intr.height)
                self._warned = True
            K, dist = intr.K, intr.dist
        return np.asarray(K, float), (None if dist is None or len(dist) == 0 else np.asarray(dist, float))

    def __call__(self, frame: Frame, markers: list[Marker]) -> list[MarkerPose]:
        import cv2

        K, dist = self._intrinsics(frame)
        poses = []
        for m in markers:
            size = self.sizes.get(m.id, self.marker_size)
            if size is None:
                continue
            n, rvecs, tvecs, errs = cv2.solvePnPGeneric(
                marker_object_points(size), np.asarray(m.corners, float).reshape(4, 1, 2), K, dist,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if n == 0:
                continue
            errs = np.asarray(errs, float).ravel()
            if not errs[0] <= self.max_error:  # also drops NaN
                continue
            if n == 1:
                ambiguity = 0.0
            else:
                ambiguity = 1.0 if errs[1] == 0 else float(errs[0] / errs[1])
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvecs[0])[0], np.asarray(tvecs[0]).ravel()
            poses.append(MarkerPose(id=m.id, T_cam_marker=T, size=size, error=float(errs[0]), ambiguity=ambiguity))
        return poses


def draw_features(image: NDArray, features: dict, intrinsics) -> NDArray:
    """A BGR copy of `image` with the pipeline's features drawn: marker outlines and ids
    (``markers``), axes at half the marker size (``marker_poses``), board corners (``board``)."""
    import cv2

    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    markers = features.get("markers") or []
    if markers:
        corners = [np.asarray(m.corners, np.float32).reshape(1, 4, 2) for m in markers]
        cv2.aruco.drawDetectedMarkers(out, corners, np.array([[m.id] for m in markers]))
    dist = intrinsics.dist if intrinsics.dist is not None and len(intrinsics.dist) else None
    for p in features.get("marker_poses") or []:
        rvec = cv2.Rodrigues(p.T_cam_marker[:3, :3])[0]
        cv2.drawFrameAxes(out, intrinsics.K, dist, rvec, p.T_cam_marker[:3, 3], p.size / 2)
    board = features.get("board")
    if board is not None:
        cv2.aruco.drawDetectedCornersCharuco(out, board.corners.reshape(-1, 1, 2).astype(np.float32),
                                             board.ids.reshape(-1, 1))
    return out
