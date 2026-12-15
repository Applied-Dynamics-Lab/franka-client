"""Fakes of the robot and the camera, to run code on `FR3Env` without ROS or hardware.

For the tests here and for scripts that drive `FR3Env` from other repos (e.g. adl-python's pivot
deploy script)::

    from fr3_gym.testing import FakeCamera, FakeRobot, FakeTime

    ft = FakeTime()
    robot = FakeRobot(ft)
    camera = FakeCamera(ft)
    camera.capture(position=(0.45, 0.0, 0.025))
    env = FR3Env(robot, TargetTask(), camera=camera, **ft.env_kwargs())

`FakeTime` replaces the clock (`now`, `sleep`): nothing waits. `FakeRobot` tracks the controller's
target perfectly and reports `contact_force` through ``O_F_ext_hat_K``; it records what was
published. `FakeCamera` returns the last `capture()` like ``arm_client.perception.Camera``.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
from scipy.spatial.transform import Rotation

JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]

# The flange pointing down (hand vertical), as at Q_READY: x_F = x_O, z_F = -z_O
R_DOWN = np.diag([1.0, -1.0, -1.0])


def pose_msg(T: np.ndarray) -> NS:
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    return NS(
        pose=NS(
            position=NS(x=T[0, 3], y=T[1, 3], z=T[2, 3]),
            orientation=NS(x=q[0], y=q[1], z=q[2], w=q[3]),
        )
    )


def transform(R=None, p=(0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = p
    return T


def state_msg(
    T_flange: np.ndarray,
    F_T_EE: np.ndarray | None = None,
    EE_T_K: np.ndarray | None = None,
    force=(0.0, 0.0, 0.0),
    torque=(0.0, 0.0, 0.0),
    q=None,
    dq=None,
    robot_mode: int = 2,
    stamp: float = 0.0,
    names=JOINT_NAMES,
) -> NS:
    """A FrankaRobotState with the flange at `T_flange`; `force`/`torque` are O_F_ext_hat_K (about K, base frame)."""
    F_T_EE = transform(p=(0, 0, 0.1034)) if F_T_EE is None else F_T_EE
    EE_T_K = np.eye(4) if EE_T_K is None else EE_T_K
    q = np.zeros(7) if q is None else np.asarray(q)
    dq = np.zeros(7) if dq is None else np.asarray(dq)
    sec = int(stamp)
    return NS(
        header=NS(stamp=NS(sec=sec, nanosec=int(round((stamp - sec) * 1e9)))),
        measured_joint_state=NS(name=list(names), position=list(q), velocity=list(dq)),
        o_t_ee=pose_msg(T_flange @ F_T_EE),
        f_t_ee=pose_msg(F_T_EE),
        ee_t_k=pose_msg(EE_T_K),
        o_f_ext_hat_k=NS(wrench=NS(force=NS(x=force[0], y=force[1], z=force[2]), torque=NS(x=torque[0], y=torque[1], z=torque[2]))),
        robot_mode=robot_mode,
        control_command_success_rate=1.0,
    )


class FakeTime:
    """A clock that jumps instead of waiting."""

    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def now(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += max(dt, 0.0)

    def env_kwargs(self) -> dict:
        """``now``, ``sleep`` and a ``pose_factory`` without arm_client, for `FR3Env(...)`."""
        return {"now": self.now, "sleep": self.sleep, "pose_factory": lambda p, o: (p, o)}


class FakeRobot:
    """Tracks the controller's target perfectly: the next state puts the tracked point on the last pose sent.

    `contact_force` (base frame, on the hand) is reported through O_F_ext_hat_K with libfranka's
    sign; `wrench_bias` (base frame, on the hand, `(6,)`) is added to it (tool gravity, estimate
    bias). Published poses go to `published`, feedforward wrenches to `wrenches`.
    """

    def __init__(self, time: FakeTime, flange_position=(0.45, 0.0, 0.55), F_T_EE=None) -> None:
        self.time = time
        self.config = NS(joint_names=JOINT_NAMES)
        self.F_T_EE = transform(p=(0, 0, 0.1034)) if F_T_EE is None else F_T_EE
        self.T_flange = transform(R_DOWN, flange_position)
        self.contact_force = np.zeros(3)
        self.wrench_bias = np.zeros(6)
        self.robot_mode = 2
        self.published = []
        self.wrenches = []
        self.streaming = False
        self.moves = []
        self.switches = []
        self.state_delay = 0.0  # age of the state at each read [s]
        self.controller_switcher_client = NS(switch_controller=self.switches.append)

    @property
    def franka_robot_state(self):
        on_hand = self.wrench_bias + np.concatenate((self.contact_force, np.zeros(3)))
        msg = state_msg(
            self.T_flange,
            F_T_EE=self.F_T_EE,
            force=-on_hand[:3],
            torque=-on_hand[3:],
            robot_mode=self.robot_mode,
            stamp=self.time.t,
        )
        return msg, self.time.t - self.state_delay

    @property
    def feedforward_force(self) -> np.ndarray:
        """The last feedforward force published (zero if none)."""
        return self.wrenches[-1][0] if self.wrenches else np.zeros(3)

    def move_to_joints(self, q):
        self.moves.append(np.asarray(q))

    def set_target_streaming(self, enabled: bool) -> None:
        self.streaming = enabled

    def publish_target(self, pose=None, force=None, torque=None) -> None:
        if force is not None or torque is not None:
            self.wrenches.append((np.zeros(3) if force is None else np.asarray(force, float), np.zeros(3) if torque is None else np.asarray(torque, float)))
        if pose is None:
            return
        position, orientation = pose
        self.published.append((np.asarray(position), orientation))
        # perfect tracking of the controller's point with the commanded orientation
        R_EE = orientation.as_matrix()
        R_F = R_EE @ self.F_T_EE[:3, :3].T
        p_F = np.asarray(position) - R_F @ self.F_T_EE[:3, 3]
        self.T_flange = transform(R_F, p_F)


class FakeCamera:
    """``latest()`` like ``arm_client.perception.Camera`` running a ``BlockTracker``; frames captured on demand."""

    def __init__(self, time: FakeTime, latency: float = 0.03):
        self.time = time
        self.latency = latency
        self.sample = None
        self.seq = 0

    def capture(self, visible=True, position=(0.45, 0.0, 0.325), tilt=0.0, edge_y=0.10, quat=None):
        """A frame captured `latency` ago and processed now. `quat` ``(qx, qy, qz, qw)``; default: the
        block tilted by `tilt` (contact_lab's: about -x, the top toward +y, ``atan2(R[1,2], R[2,2])``)."""
        self.seq += 1
        nan = float("nan")
        if quat is None:
            quat = Rotation.from_rotvec([-tilt, 0.0, 0.0]).as_quat()
        result = NS(
            visible=visible,
            position=np.asarray(position, float) if visible else np.full(3, nan),
            quat=np.asarray(quat, float) if visible else np.full(4, nan),
            tilt=tilt if visible else nan,
            edge_y=edge_y if visible else nan,
            tag_ids=(0, 1) if visible else (),
            error=0.3 if visible else nan,
        )
        frame = NS(stamp=1e9 + self.time.t - self.latency, seq=self.seq, received=self.time.t, latency=self.latency)
        self.sample = NS(result=result, frame=frame, latency=self.latency + 0.003)

    def latest(self):
        return self.sample
