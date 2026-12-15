"""The pivot block in the robot base frame, from its AprilTag (SIM2REAL_PLAN.md, perception)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .markers import MarkerPose

# tag axes (x right, y up, z out of the face) in the block frame, the tag's top towards the block's +z
_FACES = {
    "+x": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    "-x": np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
}


@dataclass(frozen=True)
class BlockEstimate:
    """The block in one frame (the frame's stamps are in `CameraSample.frame`).

    Attributes:
        T_base_block: `(4, 4)` block centre in the robot base frame [m]; axes parallel to the base's
            when the block lies in its start pose.
        tilt: rotation about the block's x axis (the pivot edge's direction) from lying [rad],
            right-handed: positive lifts the +y side.
        tag, ambiguity: the tag it comes from and that tag's `MarkerPose.ambiguity`.
    """

    T_base_block: NDArray
    tilt: float
    tag: int
    ambiguity: float


class BlockTracker:
    """Pipeline stage: ``marker_poses`` → `BlockEstimate`, or None when no block tag is seen.

    Args:
        size_x: the block's size along x [m], between the two faces that can carry a tag.
        tags: face (``+x`` or ``-x``) per tag id; each tag is centred on its face, upright.
        calibration: `CameraCalibration` with `T_base_cam`.
    """

    requires = "marker_poses"
    provides = "block"

    def __init__(self, size_x: float | None, tags: dict[int, str], calibration=None):
        if size_x is None or size_x <= 0:
            raise ValueError("block: give size_x, the block's size along x [m] (configs/perception/detector.yaml)")
        if calibration is None or calibration.T_base_cam is None:
            raise ValueError("block: no camera pose in the base frame: run fr3 calibrate extrinsics first")
        if not tags or not set(tags.values()) <= set(_FACES):
            raise ValueError(f"block: tags must map ids to a face, one of {sorted(_FACES)}: got {tags}")
        self.T_base_cam = np.asarray(calibration.T_base_cam, float)
        self._T_tag_block = {}
        for tag, face in tags.items():
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = _FACES[face], _FACES[face][:, 2] * size_x / 2
            self._T_tag_block[int(tag)] = np.linalg.inv(T)

    def __call__(self, frame, marker_poses: list[MarkerPose]) -> BlockEstimate | None:
        seen = [p for p in marker_poses if p.id in self._T_tag_block]
        if not seen:
            return None
        best = min(seen, key=lambda p: p.ambiguity)
        T = self.T_base_cam @ best.T_cam_marker @ self._T_tag_block[best.id]
        tilt = float(np.arctan2(T[2, 1], T[2, 2]))  # unaffected by the block's yaw on the table
        return BlockEstimate(T_base_block=T, tilt=tilt, tag=best.id, ambiguity=best.ambiguity)
