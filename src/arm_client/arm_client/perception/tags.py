"""Fiducial tags (AprilTag / ArUco) with OpenCV's ``cv2.aruco``: detection and pose.

The family is a setting (`tag_dictionary`): ``tag36h11`` (default), ``tag25h9``, ``tag16h5``,
``tag36h10``, ArUco ``aruco_4x4_50`` ... ``aruco_7x7_1000``, ``aruco_original``, or any
``cv2.aruco.DICT_*`` name.

Tag frame (OpenCV's): origin at the tag centre, x to the right and y up as the tag is printed,
z out of the printed face. ``size`` is the edge of the black square (not the white margin).
Corners come in OpenCV's order: top-left, top-right, bottom-right, bottom-left.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from .frames import Frame, Intrinsics

CORNER_REFINEMENT = {
    "none": cv2.aruco.CORNER_REFINE_NONE,
    "subpix": cv2.aruco.CORNER_REFINE_SUBPIX,
    "contour": cv2.aruco.CORNER_REFINE_CONTOUR,
    "apriltag": cv2.aruco.CORNER_REFINE_APRILTAG,
}


def tag_dictionary(family: str) -> cv2.aruco.Dictionary:
    """The ``cv2.aruco`` dictionary of a tag family name (see the module docstring)."""
    name = family.strip()
    candidates = [name]  # an exact cv2.aruco.DICT_* name
    lower = name.lower()
    if m := re.fullmatch(r"(?:apriltag_?)?tag_?(\d+)h(\d+)", lower):
        candidates.append(f"DICT_APRILTAG_{m[1]}h{m[2]}")
    elif m := re.fullmatch(r"aruco_?(\d)x(\d)_(\d+)", lower):
        candidates.append(f"DICT_{m[1]}X{m[2]}_{m[3]}")
    elif lower in ("aruco_original", "original"):
        candidates.append("DICT_ARUCO_ORIGINAL")
    elif m := re.fullmatch(r"aruco_mip_(\d+)h(\d+)", lower):
        candidates.append(f"DICT_ARUCO_MIP_{m[1]}h{m[2]}")
    for c in candidates:
        if c.startswith("DICT_") and hasattr(cv2.aruco, c):
            return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, c))
    raise ValueError(
        f"unknown tag family {family!r}: use e.g. tag36h11, tag25h9, tag16h5, aruco_4x4_50, "
        "aruco_original, or a cv2.aruco.DICT_* name"
    )


def tag_corners(size: float) -> NDArray:
    """`(4, 3)` corners of a tag of edge `size` in its own frame, in OpenCV's corner order."""
    h = 0.5 * size
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])


def render_tag(family: str, tag_id: int, pixels: int = 200, margin: int | None = None) -> NDArray:
    """A printable tag image (uint8, white margin of `margin` px, default one cell's worth)."""
    dictionary = tag_dictionary(family)
    marker = cv2.aruco.generateImageMarker(dictionary, int(tag_id), int(pixels))
    margin = pixels // (dictionary.markerSize + 2) if margin is None else margin
    return cv2.copyMakeBorder(marker, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255)


@dataclass(frozen=True)
class TagDetection:
    """One detected tag.

    Attributes:
        id: tag id in the family.
        corners: `(4, 2)` image corners [px], OpenCV order (TL, TR, BR, BL of the printed tag).
    """

    id: int
    corners: NDArray

    @property
    def center(self) -> NDArray:
        return self.corners.mean(axis=0)

    @property
    def side_px(self) -> float:
        """Mean edge length in the image [px] (small tags give noisy poses)."""
        return float(np.mean(np.linalg.norm(self.corners - np.roll(self.corners, -1, axis=0), axis=1)))


class TagDetector:
    """Finds tags of one family in a frame.

    Args:
        family: tag family (see `tag_dictionary`).
        corner_refinement: ``subpix`` (default), ``apriltag`` (slower, sometimes more accurate),
            ``contour`` or ``none``.
        ids: keep only these ids (None keeps all).
    """

    def __init__(self, family: str = "tag36h11", corner_refinement: str = "subpix", ids=None):
        if corner_refinement not in CORNER_REFINEMENT:
            raise ValueError(f"corner_refinement must be one of {sorted(CORNER_REFINEMENT)}")
        self.family = family
        self.ids = None if ids is None else {int(i) for i in ids}
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = CORNER_REFINEMENT[corner_refinement]
        self._detector = cv2.aruco.ArucoDetector(tag_dictionary(family), params)

    def detect(self, image_or_frame) -> list[TagDetection]:
        """Tags in a `Frame` or a uint8 image, sorted by id."""
        image = image_or_frame.gray() if isinstance(image_or_frame, Frame) else image_or_frame
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detector.detectMarkers(image)
        if ids is None:
            return []
        found = [TagDetection(int(i), c.reshape(4, 2).astype(float)) for i, c in zip(ids.ravel(), corners)]
        if self.ids is not None:
            found = [d for d in found if d.id in self.ids]
        return sorted(found, key=lambda d: d.id)


def to_matrix(rvec, tvec) -> NDArray:
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3))[0]
    T[:3, 3] = np.asarray(tvec, dtype=float).reshape(3)
    return T


def project(T_cam_obj: NDArray, points: NDArray, intrinsics: Intrinsics) -> NDArray:
    """`(N, 2)` image points [px] of `points` `(N, 3)` given in the object frame."""
    rvec = cv2.Rodrigues(T_cam_obj[:3, :3])[0]
    image, _ = cv2.projectPoints(np.asarray(points, dtype=float), rvec, T_cam_obj[:3, 3], intrinsics.K, intrinsics.dist)
    return image.reshape(-1, 2)


@dataclass(frozen=True)
class PoseSolution:
    """A pose and how well it explains the corners.

    Attributes:
        T: `(4, 4)` object pose in the camera optical frame.
        error: RMS reprojection error [px].
        ambiguity: error of the best solution / error of the second (planar targets have two
            poses that fit; near 1 = ambiguous, small = clear). NaN with one solution.
    """

    T: NDArray
    error: float
    ambiguity: float


def solve_planar_pose(
    object_points: NDArray, image_points: NDArray, intrinsics: Intrinsics, square: bool = False
) -> list[PoseSolution]:
    """Both IPPE poses of coplanar `object_points` `(N, 3)` seen at `image_points` `(N, 2)`, best first.

    `square`: the points are one tag's corners (`tag_corners`), which allows the faster
    ``SOLVEPNP_IPPE_SQUARE``. Each solution is refined (Levenberg-Marquardt).
    """
    obj = np.ascontiguousarray(object_points, dtype=np.float64).reshape(-1, 1, 3)
    img = np.ascontiguousarray(image_points, dtype=np.float64).reshape(-1, 1, 2)
    flag = cv2.SOLVEPNP_IPPE_SQUARE if square else cv2.SOLVEPNP_IPPE
    n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, intrinsics.K, intrinsics.dist, flags=flag)
    solutions = []
    for rvec, tvec in zip(rvecs[:n], tvecs[:n]):
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, intrinsics.K, intrinsics.dist, rvec.copy(), tvec.copy())
        T = to_matrix(rvec, tvec)
        residual = project(T, object_points, intrinsics) - np.asarray(image_points).reshape(-1, 2)
        solutions.append((T, float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))))
    solutions.sort(key=lambda s: s[1])
    if not solutions:
        return []
    ambiguity = solutions[0][1] / solutions[1][1] if len(solutions) > 1 and solutions[1][1] > 0 else float("nan")
    return [PoseSolution(T, e, ambiguity) for T, e in solutions]


def tag_pose(detection: TagDetection, size: float, intrinsics: Intrinsics) -> list[PoseSolution]:
    """Both poses (camera optical frame) of one tag of edge `size`, best first."""
    return solve_planar_pose(tag_corners(size), detection.corners, intrinsics, square=True)
