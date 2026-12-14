"""Eye-to-hand calibration: where the fixed camera is in the robot base frame.

A tag is fixed on the hand; the robot moves it through N poses in view. With the hand pose
``T_base_ee`` from the robot's kinematics and the tag corners seen at each pose, solve the two
unknown transforms of

    T_base_ee · T_ee_tag = T_base_cam · T_cam_tag

``T_base_cam`` (the camera) and ``T_ee_tag`` (the tag on the hand, a by-product). First
``cv2.calibrateHandEye`` (in its eye-to-hand form) for a start, then a least-squares refinement of
both on the corner reprojection error, which weighs each corner by what the camera measures.
``ee`` is any frame fixed to the hand whose pose the robot reports (``Robot.fk()``'s link).

Needs rotation about at least two different axes between poses (tilt the hand ±15-30°), and the
tag well inside the image at every pose.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .frames import Intrinsics
from .geometry import invert, make_T, transform_points
from .tags import project, solve_planar_pose, tag_corners


@dataclass(frozen=True)
class CalibrationSample:
    """One robot pose: the hand pose (base frame) and the hand tag's image corners (OpenCV order)."""

    T_base_ee: NDArray
    corners: NDArray


@dataclass(frozen=True)
class CalibrationResult:
    """
    Attributes:
        T_base_cam: `(4, 4)` camera optical frame in the base frame.
        T_ee_tag: `(4, 4)` the hand tag in the hand frame.
        rms_px: RMS corner reprojection error over all samples [px].
        sample_rms_px: `(N,)` per sample [px] (one bad sample stands out).
        position_residual_mm: `(N,)` distance between the tag position predicted by the robot
            (``T_base_ee · T_ee_tag``) and the one the camera sees on its own [mm].
        initial_T_base_cam: the closed-form start, before refinement.
    """

    T_base_cam: NDArray
    T_ee_tag: NDArray
    rms_px: float
    sample_rms_px: NDArray
    position_residual_mm: NDArray
    initial_T_base_cam: NDArray

    def summary(self) -> str:
        p = self.T_base_cam[:3, 3]
        rpy = Rotation.from_matrix(self.T_base_cam[:3, :3]).as_euler("xyz", degrees=True)
        return (
            f"camera at {np.round(p, 4).tolist()} m, rpy {np.round(rpy, 2).tolist()} deg; "
            f"reprojection {self.rms_px:.2f} px RMS (worst sample {self.sample_rms_px.max():.2f}); "
            f"tag position residual {np.median(self.position_residual_mm):.1f} mm median, "
            f"{self.position_residual_mm.max():.1f} max"
        )


def _params(T: NDArray) -> NDArray:
    return np.concatenate([Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])


def _T(params: NDArray) -> NDArray:
    return make_T(Rotation.from_rotvec(params[:3]), params[3:])


def initial_guess(samples: list[CalibrationSample], intrinsics: Intrinsics, tag_size: float) -> tuple[NDArray, NDArray]:
    """Closed form (``cv2.calibrateHandEye``, eye-to-hand): `(T_base_cam, T_ee_tag)`."""
    R_b2g, t_b2g, R_t2c, t_t2c = [], [], [], []
    for s in samples:
        T_ee_base = invert(s.T_base_ee)  # eye-to-hand: pass base→gripper where gripper→base is asked
        T_cam_tag = solve_planar_pose(tag_corners(tag_size), s.corners, intrinsics, square=True)[0].T
        R_b2g.append(T_ee_base[:3, :3])
        t_b2g.append(T_ee_base[:3, 3].reshape(3, 1))
        R_t2c.append(T_cam_tag[:3, :3])
        t_t2c.append(T_cam_tag[:3, 3].reshape(3, 1))
    R, t = cv2.calibrateHandEye(R_b2g, t_b2g, R_t2c, t_t2c, method=cv2.CALIB_HAND_EYE_PARK)
    T_base_cam = make_T(R, t.ravel())
    # the tag on the hand, averaged over the samples
    estimates = []
    for s, R_c, t_c in zip(samples, R_t2c, t_t2c):
        estimates.append(invert(s.T_base_ee) @ T_base_cam @ make_T(R_c, t_c.ravel()))
    R_mean = Rotation.from_matrix(np.stack([E[:3, :3] for E in estimates])).mean()
    T_ee_tag = make_T(R_mean, np.mean([E[:3, 3] for E in estimates], axis=0))
    return T_base_cam, T_ee_tag


def calibrate_eye_to_hand(
    samples: list[CalibrationSample], intrinsics: Intrinsics, tag_size: float
) -> CalibrationResult:
    """Camera pose in the base frame from hand poses and the hand tag's corners (see the module docstring)."""
    if len(samples) < 4:
        raise ValueError(f"need at least 4 samples (10-20 recommended), got {len(samples)}")
    corners_tag = tag_corners(tag_size)
    T_base_cam0, T_ee_tag0 = initial_guess(samples, intrinsics, tag_size)
    measured = np.stack([s.corners for s in samples])  # (N, 4, 2)

    def predicted(x):
        T_cam_base = invert(_T(x[:6]))
        T_ee_tag = _T(x[6:])
        return np.stack([project(T_cam_base @ s.T_base_ee @ T_ee_tag, corners_tag, intrinsics) for s in samples])

    def residuals(x):
        return (predicted(x) - measured).ravel()

    x0 = np.concatenate([_params(T_base_cam0), _params(T_ee_tag0)])
    solution = least_squares(residuals, x0, loss="soft_l1", f_scale=1.0, x_scale="jac")
    x = solution.x
    T_base_cam, T_ee_tag = _T(x[:6]), _T(x[6:])

    err = predicted(x) - measured
    per_corner = np.sum(err**2, axis=2)  # (N, 4)
    sample_rms = np.sqrt(per_corner.mean(axis=1))
    position_residual = []
    for s in samples:
        T_cam_tag = solve_planar_pose(corners_tag, s.corners, intrinsics, square=True)[0].T
        seen = (T_base_cam @ T_cam_tag)[:3, 3]
        robot = transform_points(s.T_base_ee @ T_ee_tag, np.zeros((1, 3)))[0]
        position_residual.append(1e3 * np.linalg.norm(seen - robot))
    return CalibrationResult(
        T_base_cam=T_base_cam,
        T_ee_tag=T_ee_tag,
        rms_px=float(np.sqrt(per_corner.mean())),
        sample_rms_px=sample_rms,
        position_residual_mm=np.array(position_residual),
        initial_T_base_cam=T_base_cam0,
    )


def calibration_poses(
    center: NDArray,
    R_center: NDArray,
    n: int = 16,
    position_span: float = 0.08,
    angle_span_deg: float = 25.0,
    seed: int = 0,
) -> list[NDArray]:
    """`n` hand poses `(4, 4)` around a center pose: positions in a box of ±`position_span`, rotations
    up to `angle_span_deg` about random axes (always more than one axis, as the solver needs).

    The first pose is the center itself.
    """
    rng = np.random.default_rng(seed)
    poses = [make_T(R_center, center)]
    while len(poses) < n:
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = np.deg2rad(rng.uniform(0.4, 1.0) * angle_span_deg)
        R = Rotation.from_rotvec(axis * angle).as_matrix() @ R_center
        p = np.asarray(center, dtype=float) + rng.uniform(-position_span, position_span, 3)
        poses.append(make_T(R, p))
    return poses
