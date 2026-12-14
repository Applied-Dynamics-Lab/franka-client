"""A consistent sample of the arm, from one ``FrankaRobotState`` message.

Everything a task observes comes from a single message, so the joint state, the flange pose and
the wrench estimate describe the same instant. Pure numpy: works on the ROS message or on any
object with the same fields (tests).

Frames: ``O`` the robot base, ``F`` the flange (``fr3_link8``, same orientation as ``fr3_link7``),
``EE`` the end effector configured in Desk, ``K`` the stiffness frame (where libfranka takes the
moment of ``O_F_ext_hat_K``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from .block import BlockObservation

# Fingertip centre in the flange frame: hand TCP (0.1034 past the flange) + 5 cm protrusion,
# as in contact_lab (sim_envs.newton.fr3 TCP_OFFSET + PivotConfig.finger_protrusion). Measure it.
DEFAULT_TIP_IN_FLANGE = (0.0, 0.0, 0.1034 + 0.05)

# libfranka's O_F_ext_hat_K is the wrench the robot applies to the environment; the tasks use the
# wrench the contact applies to the hand (contact_lab's flange wrench). Verify at stage 2.
DEFAULT_WRENCH_SIGN = -1.0

# FrankaRobotState.robot_mode values that end an episode
ROBOT_MODE_NAMES = {
    0: "other",
    1: "idle",
    2: "move",
    3: "guiding",
    4: "reflex",
    5: "user_stopped",
    6: "automatic_error_recovery",
}
FAULT_MODES = (4, 5, 6)


def pose_to_matrix(pose) -> NDArray:
    """4x4 transform from a ``geometry_msgs/Pose``."""
    p, o = pose.position, pose.orientation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([o.x, o.y, o.z, o.w]).as_matrix()
    T[:3, 3] = [p.x, p.y, p.z]
    return T


def invert(T: NDArray) -> NDArray:
    """Inverse of a rigid 4x4 transform."""
    R, p = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ p
    return out


def transform_point(T: NDArray, p) -> NDArray:
    return T[:3, :3] @ np.asarray(p, dtype=float) + T[:3, 3]


@dataclass
class Snapshot:
    """The arm at one instant [m, rad, N, N m, s].

    Attributes:
        stamp: the message's header time [s] (robot driver clock).
        received: when the message arrived (``time.monotonic()``) [s].
        q, dq: `(7,)` measured joint positions and velocities.
        T_flange: `(4, 4)` flange pose in the base frame.
        F_T_EE: `(4, 4)` end effector (the point Desk / the controller tracks) in the flange frame.
        fingertip: `(3,)` fingertip centre in the base frame.
        wrench_flange: `(6,)` force and moment the contact applies to the hand, about the flange,
            in the flange frame (contact_lab's ``flange_wrench``).
        force_base: `(3,)` the same force in the base frame.
        robot_mode: ``FrankaRobotState.robot_mode``.
        command_success_rate: libfranka's ``control_command_success_rate``.
        block: the block from the camera at this tick (`FR3Env` with a camera), else None.
    """

    stamp: float
    received: float
    q: NDArray
    dq: NDArray
    T_flange: NDArray
    F_T_EE: NDArray
    fingertip: NDArray
    wrench_flange: NDArray
    force_base: NDArray
    robot_mode: int
    command_success_rate: float
    extra: dict = field(default_factory=dict)
    block: BlockObservation | None = None

    @property
    def force_norm(self) -> float:
        return float(np.linalg.norm(self.force_base))

    @property
    def faulted(self) -> bool:
        return self.robot_mode in FAULT_MODES


def _joint_vector(js, joint_names: list[str] | None, field_name: str) -> NDArray:
    values = np.asarray(getattr(js, field_name), dtype=float)
    if joint_names is None or not js.name:
        return values[:7].copy()
    index = {name: i for i, name in enumerate(js.name)}
    missing = [n for n in joint_names if n not in index]
    if missing:
        raise ValueError(f"Joints missing from FrankaRobotState.measured_joint_state: {missing}")
    return np.array([values[index[n]] for n in joint_names])


def flange_wrench(T_flange: NDArray, T_K: NDArray, force_O: NDArray, moment_K_O: NDArray) -> tuple[NDArray, NDArray]:
    """Move a base-frame wrench taken about ``K`` to the flange: `(force_F, moment_F)` in the flange frame.

    The moment about the flange is ``m_F = m_K + (p_K - p_F) x f``.
    """
    r = T_K[:3, 3] - T_flange[:3, 3]
    moment_F_O = moment_K_O + np.cross(r, force_O)
    R = T_flange[:3, :3]
    return R.T @ force_O, R.T @ moment_F_O


def snapshot_from_state(
    msg,
    received: float,
    tip_in_flange=DEFAULT_TIP_IN_FLANGE,
    wrench_sign: float = DEFAULT_WRENCH_SIGN,
    joint_names: list[str] | None = None,
) -> Snapshot:
    """Build a `Snapshot` from a ``franka_msgs/FrankaRobotState``.

    Args:
        msg: the message (or an object with the same fields).
        received: its arrival time (``time.monotonic()``).
        tip_in_flange: `(3,)` fingertip centre in the flange frame.
        wrench_sign: factor applied to ``O_F_ext_hat_K`` to get the wrench on the hand.
        joint_names: order of `q`/`dq`; None keeps the message order.
    """
    O_T_EE = pose_to_matrix(msg.o_t_ee.pose)
    F_T_EE = pose_to_matrix(msg.f_t_ee.pose)
    EE_T_K = pose_to_matrix(msg.ee_t_k.pose)
    T_flange = O_T_EE @ invert(F_T_EE)
    T_K = O_T_EE @ EE_T_K

    w = msg.o_f_ext_hat_k.wrench
    force_O = wrench_sign * np.array([w.force.x, w.force.y, w.force.z])
    moment_K = wrench_sign * np.array([w.torque.x, w.torque.y, w.torque.z])
    force_F, moment_F = flange_wrench(T_flange, T_K, force_O, moment_K)

    stamp = msg.header.stamp
    return Snapshot(
        stamp=stamp.sec + 1e-9 * stamp.nanosec,
        received=received,
        q=_joint_vector(msg.measured_joint_state, joint_names, "position"),
        dq=_joint_vector(msg.measured_joint_state, joint_names, "velocity"),
        T_flange=T_flange,
        F_T_EE=F_T_EE,
        fingertip=transform_point(T_flange, tip_in_flange),
        wrench_flange=np.concatenate((force_F, moment_F)),
        force_base=force_O,
        robot_mode=int(msg.robot_mode),
        command_success_rate=float(msg.control_command_success_rate),
    )


def raw_observation(snapshot: Snapshot) -> dict[str, NDArray | float]:
    """The measurements in contact_lab's ``observe()`` names, for its observation functions.

    ``robot_q``, ``robot_qd`` `(7,)`, ``fingertip`` `(3,)` (base frame), ``flange_wrench`` `(6,)`
    (on the hand, about the flange, flange frame), and with a camera ``block_pos`` `(3,)`,
    ``block_quat`` `(4,)` ``(qx, qy, qz, qw)``, ``tilt``, ``slip``. One env, no batch axis:
    contact_lab's functions take `(n, ...)`, so add one (``{k: np.asarray(v)[None] ...}``).
    """
    obs: dict[str, NDArray | float] = {
        "robot_q": snapshot.q,
        "robot_qd": snapshot.dq,
        "fingertip": snapshot.fingertip,
        "flange_wrench": snapshot.wrench_flange,
    }
    if snapshot.block is not None:
        obs.update(snapshot.block.obs())
    return obs


def controller_target(
    fingertip_target: NDArray,
    R_flange: NDArray,
    tip_in_flange,
    point_in_flange: NDArray,
) -> NDArray:
    """Flange-relative point the controller tracks, placed so the fingertip lands on `fingertip_target`.

    With the flange orientation held at `R_flange`, the flange sits at
    ``fingertip_target - R_flange @ tip_in_flange`` and the tracked point at
    ``p_flange + R_flange @ point_in_flange``. With the server's ``ee_offset`` set to the fingertip,
    ``point_in_flange == tip_in_flange`` and this is `fingertip_target` itself.
    """
    p_flange = np.asarray(fingertip_target, dtype=float) - R_flange @ np.asarray(tip_in_flange, dtype=float)
    return p_flange + R_flange @ np.asarray(point_in_flange, dtype=float)
