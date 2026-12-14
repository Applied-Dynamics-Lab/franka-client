"""Rigid transforms and the camera extrinsics file (``configs/perception/extrinsics.yaml``)."""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation


def make_T(R=None, p=(0.0, 0.0, 0.0)) -> NDArray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R.as_matrix() if isinstance(R, Rotation) else np.asarray(R, dtype=float)
    T[:3, 3] = np.asarray(p, dtype=float)
    return T


def invert(T: NDArray) -> NDArray:
    R, p = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ p
    return out


def transform_points(T: NDArray, points) -> NDArray:
    points = np.asarray(points, dtype=float)
    return points @ T[:3, :3].T + T[:3, 3]


def quat_xyzw(R: NDArray) -> NDArray:
    """`(4,)` quaternion ``(qx, qy, qz, qw)`` of a rotation matrix, with ``qw >= 0``.

    The sim's block starts at the identity and pivots by less than 180°, so its quaternion keeps
    ``qw > 0``; this sign makes the measured one match it.
    """
    q = Rotation.from_matrix(R).as_quat()
    return -q if q[3] < 0 else q


def rotation_angle(R_a: NDArray, R_b: NDArray) -> float:
    """Angle of the rotation between two orientations [rad]."""
    return float(Rotation.from_matrix(R_a.T @ R_b).magnitude())


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> NDArray:
    """Pose of a camera optical frame (x right, y down, z forward) at `eye` looking at `target`."""
    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:
        raise ValueError("look_at: viewing direction parallel to up")
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return make_T(np.column_stack([x, y, z]), eye)


def T_to_dict(T: NDArray) -> dict:
    return {
        "position": [round(float(v), 6) for v in T[:3, 3]],
        "quaternion_xyzw": [round(float(v), 8) for v in Rotation.from_matrix(T[:3, :3]).as_quat()],
    }


def T_from_dict(data: dict) -> NDArray:
    return make_T(Rotation.from_quat(data["quaternion_xyzw"]), data["position"])


def default_extrinsics_path() -> Path:
    from arm_client import CONFIG_DIR

    return CONFIG_DIR / "perception" / "extrinsics.yaml"


@dataclass
class CameraExtrinsics:
    """Camera optical frame in the robot base frame.

    Attributes:
        T_base_cam: `(4, 4)` the pose.
        calibrated: False while it is a hand-measured guess (block poses then are not trusted:
            `fr3_gym` refuses a task that observes the block unless told otherwise).
        info: how it was obtained (method, date, residuals), free form.
    """

    T_base_cam: NDArray
    calibrated: bool = False
    info: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> CameraExtrinsics:
        path = Path(path) if path is not None else default_extrinsics_path()
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(T_from_dict(data["T_base_cam"]), bool(data.get("calibrated", False)), dict(data.get("info") or {}))

    def to_yaml(self, path: str | Path | None = None, header: str = "") -> Path:
        path = Path(path) if path is not None else default_extrinsics_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        info = {"written": datetime.datetime.now().isoformat(timespec="seconds"), **self.info}
        body = yaml.safe_dump(
            {"T_base_cam": T_to_dict(self.T_base_cam), "calibrated": self.calibrated, "info": _plain(info)},
            sort_keys=False,
        )
        path.write_text(header + body)
        return path


def _plain(value):
    """numpy → plain Python, for yaml."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value
