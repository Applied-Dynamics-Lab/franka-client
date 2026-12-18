"""The pivot block from its tags: pose in the robot base frame, tilt and pivot-edge position.

    tracker = BlockTracker(BlockTrackerConfig.from_yaml(), CameraExtrinsics.from_yaml().T_base_cam)
    camera = Camera(make_source(CameraConfig.from_yaml()), detector=tracker)

Conventions are contact_lab's (``tasks/pivot/task.py``), so the values can go into the policy's
observation unchanged:

- block frame: origin at the box centre, axes along its edges; at rest, x along the depth
  (10 cm), y along the width (20 cm, the push direction), z up (height 5 cm). The fingertip
  pushes the -y face; the pivot edge is the bottom edge on the +y side.
- ``block_pos`` `(3,)`: the centre in the base frame; ``block_quat`` `(4,)`: ``(qx, qy, qz, qw)``,
  ``qw >= 0``.
- ``tilt``: rotation about x that moves the top toward +y, ``atan2(R[1,2], R[2,2])`` [rad].
- ``edge_y``: y of the pivot edge in the base frame; the sim's ``slip`` is ``edge_y`` minus its
  value at the start (`fr3_gym` keeps that reference per episode).

Tags (``configs/perception/block.yaml``): each has an id, its centre in the block frame and the
face it is on. On a face the printed tag is upright (its y along block +z for the side faces);
``rotation_deg`` turns it about the face normal if it is printed rotated. All visible tags are
solved together (one PnP), which is far less ambiguous than one small tag.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from .frames import Frame
from .geometry import invert, make_T, quat_xyzw, rotation_angle, transform_points
from .tags import PoseSolution, TagDetection, TagDetector, project, solve_planar_pose, tag_corners, to_matrix

# face → (tag x, tag y, tag z) in the block frame; tag z is the outward normal, tag y "up"
FACE_AXES = {
    "+x": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "-x": ((0, -1, 0), (0, 0, 1), (-1, 0, 0)),
    "+y": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "-y": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "+z": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "-z": ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
}


def default_block_config_path() -> Path:
    from arm_client import CONFIG_DIR

    return CONFIG_DIR / "perception" / "block.yaml"


@dataclass(frozen=True)
class BlockGeometry:
    """Box extents [m], named as contact_lab's ``PivotConfig``: `width` along y, `depth` along x, `height` along z."""

    width: float = 0.20
    depth: float = 0.10
    height: float = 0.05

    @property
    def half_extents(self) -> NDArray:
        return 0.5 * np.array([self.depth, self.width, self.height])


@dataclass(frozen=True)
class TagMount:
    """A tag glued on the block.

    Attributes:
        id: tag id.
        position: `(3,)` tag centre in the block frame [m] (on the face).
        face: ``+x``, ``-x``, ``+y``, ``-y``, ``+z`` or ``-z``.
        rotation_deg: rotation of the printed tag about the face normal [deg].
    """

    id: int
    position: tuple[float, float, float]
    face: str = "+x"
    rotation_deg: float = 0.0

    @property
    def T_block_tag(self) -> NDArray:
        if self.face not in FACE_AXES:
            raise ValueError(f"tag {self.id}: face must be one of {sorted(FACE_AXES)}, got {self.face!r}")
        R = np.column_stack([np.asarray(a, dtype=float) for a in FACE_AXES[self.face]])
        R = R @ Rotation.from_euler("z", self.rotation_deg, degrees=True).as_matrix()
        return make_T(R, self.position)


@dataclass
class BlockTrackerConfig:
    """``configs/perception/block.yaml``.

    Attributes:
        tag_family: see `tags.tag_dictionary` (``tag36h11``, ``aruco_4x4_50``, ...).
        tag_size: black-square edge of the block's tags [m].
        corner_refinement: ``subpix``, ``apriltag``, ``contour`` or ``none``.
        block: the box.
        tags: the tags on it.
        max_reprojection_error: a pose that explains the corners worse than this [px RMS] is
            rejected (estimate not visible).
        ambiguity_ratio: above this best/second error ratio the two planar poses are considered
            ambiguous, and the one closer to the previous orientation (or to the block lying
            flat) is taken.
        prior_timeout: the previous orientation is used as prior for this long after it was seen [s].
    """

    tag_family: str = "tag36h11"
    tag_size: float = 0.030
    corner_refinement: str = "subpix"
    block: BlockGeometry = field(default_factory=BlockGeometry)
    tags: list[TagMount] = field(default_factory=list)
    max_reprojection_error: float = 2.0
    ambiguity_ratio: float = 0.6
    prior_timeout: float = 1.0

    def __post_init__(self):
        ids = [t.id for t in self.tags]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate tag ids on the block: {ids}")
        half = self.block.half_extents
        for tag in self.tags:
            normal = tag.T_block_tag[:3, 2]
            axis = int(np.argmax(np.abs(normal)))
            offset = float(np.dot(np.asarray(tag.position, dtype=float), normal))
            if abs(offset - half[axis]) > 1e-3:
                raise ValueError(
                    f"tag {tag.id} at {tag.position} is not on the {tag.face} face "
                    f"(that face is at {half[axis]:.3f} m from the centre)"
                )

    @classmethod
    def from_dict(cls, data: dict) -> BlockTrackerConfig:
        data = dict(data)
        block = BlockGeometry(**data.pop("block", {}))
        tags = [TagMount(int(t["id"]), tuple(float(v) for v in t["position"]), t.get("face", "+x"), float(t.get("rotation_deg", 0.0))) for t in data.pop("tags", [])]
        unknown = set(data) - {"tag_family", "tag_size", "corner_refinement", "max_reprojection_error", "ambiguity_ratio", "prior_timeout"}
        if unknown:
            raise ValueError(f"unknown block config keys: {sorted(unknown)}")
        return cls(block=block, tags=tags, **data)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> BlockTrackerConfig:
        path = Path(path) if path is not None else default_block_config_path()
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))


def tilt_and_edge(R_base_block: NDArray, block_pos: NDArray, block: BlockGeometry) -> tuple[float, float]:
    """contact_lab's tilt and the pivot edge's y, from the block pose in the base frame.

    Same formulas as ``contact_lab.tasks.pivot.task.tilt_and_slip``, with the edge's absolute y
    (the sim subtracts its nominal start, ``PivotConfig.pivot_y``).
    """
    zy, zz, yy = R_base_block[1, 2], R_base_block[2, 2], R_base_block[1, 1]
    tilt = float(np.arctan2(zy, zz))
    edge_y = float(block_pos[1] + yy * 0.5 * block.width - zy * 0.5 * block.height)
    return tilt, edge_y


@dataclass(frozen=True)
class BlockEstimate:
    """The block in one frame.

    Attributes:
        visible: a pose was found (False: no known tag, or a rejected pose; the rest is NaN).
        position: `(3,)` block centre, base frame [m].
        quat: `(4,)` block orientation ``(qx, qy, qz, qw)``, ``qw >= 0``.
        tilt: contact_lab's tilt [rad].
        edge_y: pivot edge y, base frame [m].
        T_base_block: `(4, 4)`.
        T_cam_block: `(4, 4)` in the camera optical frame.
        tag_ids: ids used.
        error: RMS reprojection error [px].
        ambiguity: best/second planar solution error ratio (NaN: not planar or one solution).
        detections: all tags of the family seen in the frame (for drawing and logs).
        reason: why not visible.
    """

    visible: bool
    position: NDArray
    quat: NDArray
    tilt: float
    edge_y: float
    T_base_block: NDArray
    T_cam_block: NDArray
    tag_ids: tuple[int, ...] = ()
    error: float = float("nan")
    ambiguity: float = float("nan")
    detections: tuple[TagDetection, ...] = ()
    reason: str = ""

    @classmethod
    def not_visible(cls, reason: str, detections=(), tag_ids=(), error=float("nan")) -> BlockEstimate:
        nan3, nan44 = np.full(3, np.nan), np.full((4, 4), np.nan)
        return cls(False, nan3, np.full(4, np.nan), float("nan"), float("nan"), nan44, nan44,
                   tuple(tag_ids), error, float("nan"), tuple(detections), reason)

    def as_dict(self) -> dict:
        """Flat values for a log stream (``block_pos``, ``block_quat``, ``tilt``, ...)."""
        return {
            "visible": float(self.visible),
            "block_pos": self.position,
            "block_quat": self.quat,
            "tilt": self.tilt,
            "edge_y": self.edge_y,
            "n_tags": float(len(self.tag_ids)),
            "error_px": self.error,
            "ambiguity": self.ambiguity,
        }


def _coplanar(points: NDArray, tol: float = 1e-4) -> bool:
    centered = points - points.mean(axis=0)
    return bool(np.linalg.svd(centered, compute_uv=False)[-1] < tol * np.sqrt(len(points)))


class BlockTracker:
    """Frame → `BlockEstimate`. Callable, so it is a `Camera` detector.

    Keeps the last orientation as a prior to resolve planar ambiguities; call it from one thread
    (the camera worker).

    Args:
        config: tags and block.
        T_base_cam: `(4, 4)` camera optical frame in the base frame (`CameraExtrinsics`).
    """

    def __init__(self, config: BlockTrackerConfig, T_base_cam: NDArray):
        if not config.tags:
            raise ValueError("the block config lists no tags")
        self.config = config
        self.T_base_cam = np.asarray(T_base_cam, dtype=float)
        self.mounts = {t.id: t for t in config.tags}
        self._T_block_tag = {t.id: t.T_block_tag for t in config.tags}
        self._corners = tag_corners(config.tag_size)
        self.detector = TagDetector(config.tag_family, config.corner_refinement)
        self._prior: NDArray | None = None  # R_base_block
        self._prior_time = -np.inf

    def reset_prior(self) -> None:
        self._prior, self._prior_time = None, -np.inf

    def __call__(self, frame: Frame) -> BlockEstimate:
        detections = self.detector.detect(frame)
        return self.estimate(detections, frame)

    def estimate(self, detections: list[TagDetection], frame: Frame) -> BlockEstimate:
        known = [d for d in detections if d.id in self.mounts]
        if not known:
            return BlockEstimate.not_visible("no block tag in view", detections)
        object_points = np.vstack([transform_points(self._T_block_tag[d.id], self._corners) for d in known])
        image_points = np.vstack([d.corners for d in known])
        intrinsics = frame.intrinsics

        if len(known) == 1:
            T_tag_block = invert(self._T_block_tag[known[0].id])
            solutions = [
                PoseSolution(s.T @ T_tag_block, s.error, s.ambiguity)
                for s in solve_planar_pose(self._corners, known[0].corners, intrinsics, square=True)
            ]
        elif _coplanar(object_points):
            solutions = solve_planar_pose(object_points, image_points, intrinsics)
        else:
            solutions = self._solve_general(object_points, image_points, intrinsics)
        ids = tuple(d.id for d in known)
        if not solutions:
            return BlockEstimate.not_visible("no pose", detections, ids)

        best = self._choose(solutions, frame.received)
        if not best.error <= self.config.max_reprojection_error:
            return BlockEstimate.not_visible(f"reprojection error {best.error:.1f} px", detections, ids, best.error)

        T_base_block = self.T_base_cam @ best.T
        R, p = T_base_block[:3, :3], T_base_block[:3, 3]
        self._prior, self._prior_time = R.copy(), frame.received
        tilt, edge_y = tilt_and_edge(R, p, self.config.block)
        return BlockEstimate(True, p.copy(), quat_xyzw(R), tilt, edge_y, T_base_block, best.T,
                             ids, best.error, best.ambiguity, tuple(detections))

    def _choose(self, solutions: list[PoseSolution], now: float) -> PoseSolution:
        best = solutions[0]
        if len(solutions) < 2 or not best.ambiguity > self.config.ambiguity_ratio:
            return best
        # ambiguous: the solution closest to the last orientation, else to the block lying flat
        prior = self._prior if (self._prior is not None and now - self._prior_time <= self.config.prior_timeout) else np.eye(3)
        R_base_cam = self.T_base_cam[:3, :3]
        return min(solutions[:2], key=lambda s: rotation_angle(prior, R_base_cam @ s.T[:3, :3]))

    @staticmethod
    def _solve_general(object_points, image_points, intrinsics) -> list[PoseSolution]:
        obj = np.ascontiguousarray(object_points, dtype=np.float64).reshape(-1, 1, 3)
        img = np.ascontiguousarray(image_points, dtype=np.float64).reshape(-1, 1, 2)
        ok, rvec, tvec = cv2.solvePnP(obj, img, intrinsics.K, intrinsics.dist, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return []
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, intrinsics.K, intrinsics.dist, rvec, tvec)
        T = to_matrix(rvec, tvec)
        residual = project(T, object_points, intrinsics) - image_points
        return [PoseSolution(T, float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))), float("nan"))]
