"""Teleoperate the end effector from a web browser: drag a gizmo, the robot follows.

    robot = Robot(namespace="fr3")
    robot.wait_until_ready()
    teleop = ViserTeleop(robot)
    teleop.start()          # open http://localhost:8080
    ...
    teleop.stop()

The gizmo's pose is sent as the pose target of ``fr3_pose_controller``, which plans a
jerk-limited move (Ruckig) from the robot's current state to every new target: the robot moves
smoothly toward the gizmo and stops there, with the speed and acceleration limits of
``configs/controllers/fr3_pose/default.yaml``. Targets are sent at ``rate_hz``, only when the
gizmo has moved by more than a deadband, and clipped into the controller's workspace box.

GUI: **Hold** freezes the target where the robot is (the gizmo is ignored until released),
**Snap gizmo to robot** puts the gizmo back on the end effector, **Home** moves the robot home
(through ``joint_trajectory_controller``) and comes back to teleoperation.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from arm_client import CONFIG_DIR
from arm_client.robot import Pose, Robot
from arm_client.teleop.base_teleop import BaseTeleop

__all__ = ["ViserTeleop", "ViserTeleopConfig"]


@dataclass(kw_only=True)
class ViserTeleopConfig:
    """Settings of the browser teleoperation.

    Args:
        controller: controller that receives the pose targets.
        param_file: parameters loaded on the controller at start (speed limits, workspace box);
            None keeps what it runs with.
        rate_hz: how often the gizmo is read and a new target sent [Hz].
        position_deadband: smallest gizmo move that sends a new target [m].
        rotation_deadband: smallest gizmo rotation that sends a new target [rad].
        gizmo_scale: size of the gizmo in the 3D view.
    """

    controller: str = "fr3_pose_controller"
    param_file: Path | None = field(default_factory=lambda: CONFIG_DIR / "controllers" / "fr3_pose" / "default.yaml")
    rate_hz: float = 30.0
    position_deadband: float = 5e-4
    rotation_deadband: float = 5e-3
    gizmo_scale: float = 0.2


def _wxyz(rotation: Rotation) -> np.ndarray:
    return rotation.as_quat()[[3, 0, 1, 2]]


def _rotation(wxyz) -> Rotation:
    w, x, y, z = np.asarray(wxyz, dtype=float)
    return Rotation.from_quat([x, y, z, w])


class ViserTeleop(BaseTeleop):
    """Browser gizmo → ``fr3_pose_controller`` pose target. See the module docstring.

    Args:
        robot: a ready robot (``wait_until_ready`` done).
        config: settings; defaults to `ViserTeleopConfig()`.
        server: the viser server to draw in; defaults to the robot's visualizer
            (http://localhost:8080).
    """

    def __init__(self, robot: Robot, config: ViserTeleopConfig | None = None, server=None) -> None:
        self._robot = robot
        self.config = config or ViserTeleopConfig()
        if self.config.rate_hz <= 0:
            raise ValueError(f"rate_hz must be > 0, got {self.config.rate_hz}")
        self._visualizer = None
        if server is None:
            self._visualizer = robot.visualizer
            server = self._visualizer.server
        self._server = server

        self.workspace_min: np.ndarray | None = None
        self.workspace_max: np.ndarray | None = None
        self.last_sent: Pose | None = None  # the last pose target sent
        self.holding = False

        self._lock = threading.Lock()
        self._requests: list[str] = []  # GUI requests, run by the loop thread
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._gizmo = None
        self._commanded = None
        self._status = None
        self._gui: list = []

    # -- BaseTeleop ---------------------------------------------------------------------------

    @property
    def target_position(self) -> np.ndarray:
        """Position of the gizmo [m], base frame."""
        return np.array(self._gizmo.position, dtype=float)

    @property
    def target_orientation(self) -> np.ndarray:
        """Orientation of the gizmo, (w, x, y, z)."""
        return np.array(self._gizmo.wxyz, dtype=float)

    def start(self) -> None:
        """Switch to the controller, place the gizmo on the end effector and start following it."""
        if self._thread is not None:
            raise RuntimeError("ViserTeleop is already started")
        self._setup()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="viser_teleop", daemon=True)
        self._thread.start()

    def _setup(self) -> None:
        """Everything `start` does but the loop thread (tests drive `step` by hand)."""
        self._activate_controller()
        pose = self._robot.end_effector_pose
        scene = self._server.scene
        self._gizmo = scene.add_transform_controls(
            "/teleop/gizmo", scale=self.config.gizmo_scale, position=pose.position, wxyz=_wxyz(pose.orientation)
        )
        self._commanded = scene.add_frame(
            "/teleop/commanded", axes_length=0.06, axes_radius=0.004, position=pose.position, wxyz=_wxyz(pose.orientation)
        )
        self._build_gui()
        self._send(pose)

    def stop(self) -> None:
        """Stop following the gizmo and hold the robot where it is."""
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._thread = None
        try:
            self._robot.set_target(pose=self._robot.end_effector_pose)
        finally:
            for handle in [self._gizmo, self._commanded, *self._gui]:
                if handle is not None:
                    handle.remove()
            self._gizmo = self._commanded = self._status = None
            self._gui = []

    def wait(self) -> None:
        """Block until `stop` is called (e.g. from another thread) or Ctrl-C."""
        while not self._stop.wait(0.2):
            pass

    # -- loop ---------------------------------------------------------------------------------

    def step(self) -> None:
        """One tick: run the GUI requests, then send the gizmo's pose if it moved."""
        with self._lock:
            requests, self._requests = self._requests, []
        for request in requests:
            getattr(self, f"_do_{request}")()

        if self._visualizer is not None:
            self._visualizer.update_robot_config(self._robot.q)
        if self.holding:
            return
        target = self.clip(Pose(self.target_position, _rotation(self.target_orientation)))
        if self._moved(target):
            self._send(target)

    def _loop(self) -> None:
        period = 1.0 / self.config.rate_hz
        next_tick = time.monotonic()
        while not self._stop.is_set():
            try:
                self.step()
            except Exception as e:  # noqa: BLE001 - keep the robot holding rather than a dead thread
                print(f"[viser_teleop] stopped following the gizmo: {e!r}")
                self.holding = True
                self._set_status(f"error: {e}")
            next_tick += period
            self._stop.wait(max(0.0, next_tick - time.monotonic()))

    def clip(self, pose: Pose) -> Pose:
        """``pose`` with its position clipped into the controller's workspace box (if known)."""
        if self.workspace_min is None or self.workspace_max is None:
            return pose
        return Pose(np.clip(pose.position, self.workspace_min, self.workspace_max), pose.orientation)

    def _moved(self, target: Pose) -> bool:
        if self.last_sent is None:
            return True
        moved = np.linalg.norm(target.position - self.last_sent.position) > self.config.position_deadband
        turned = (target.orientation * self.last_sent.orientation.inv()).magnitude() > self.config.rotation_deadband
        return bool(moved or turned)

    def _send(self, pose: Pose) -> None:
        self._robot.set_target(pose=pose)
        self.last_sent = pose.copy()
        if self._commanded is not None:
            self._commanded.position = pose.position
            self._commanded.wxyz = _wxyz(pose.orientation)

    # -- controller ---------------------------------------------------------------------------

    def _activate_controller(self) -> None:
        robot, cfg = self._robot, self.config
        robot.controller_switcher_client.switch_controller(cfg.controller)
        params = getattr(robot, f"{cfg.controller}_parameters_client", None)
        if params is None:
            return
        if cfg.param_file is not None:
            params.load_param_config(cfg.param_file)
        try:
            enabled, lower, upper = params.get_parameters(["workspace.enabled", "workspace.min", "workspace.max"])
        except Exception as e:  # noqa: BLE001 - the controller clips anyway; only the preview is lost
            print(f"[viser_teleop] could not read the workspace box ({e!r}); the gizmo is not clipped")
            return
        if enabled:
            self.workspace_min = np.asarray(lower, dtype=float)
            self.workspace_max = np.asarray(upper, dtype=float)

    # -- GUI ----------------------------------------------------------------------------------

    def _request(self, name: str) -> None:
        with self._lock:
            self._requests.append(name)

    def _build_gui(self) -> None:
        gui = self._server.gui
        folder = gui.add_folder("Teleoperation")
        with folder:
            hold = gui.add_checkbox("Hold", initial_value=False)
            snap = gui.add_button("Snap gizmo to robot")
            home = gui.add_button("Home")
            self._status = gui.add_text("Status", initial_value="following the gizmo", disabled=True)

        @hold.on_update
        def _(_event) -> None:
            self._request("hold" if hold.value else "release")

        snap.on_click(lambda _event: self._request("snap"))
        home.on_click(lambda _event: self._request("home"))
        self._gui = [folder]  # removing the folder removes its widgets

    def _set_status(self, text: str) -> None:
        if self._status is not None:
            self._status.value = text

    def _snap_gizmo(self) -> Pose:
        pose = self._robot.end_effector_pose
        self._gizmo.position = pose.position
        self._gizmo.wxyz = _wxyz(pose.orientation)
        return pose

    def _do_hold(self) -> None:
        self.holding = True
        self._send(self._robot.end_effector_pose)
        self._set_status("holding: the gizmo is ignored")

    def _do_release(self) -> None:
        self._snap_gizmo()  # resume from where the robot is, not from where the gizmo was left
        self.holding = False
        self._set_status("following the gizmo")

    def _do_snap(self) -> None:
        self._send(self._snap_gizmo())

    def _do_home(self) -> None:
        self._set_status("homing")
        self._robot.home()
        self._activate_controller()
        self._send(self._snap_gizmo())
        self._set_status("holding: the gizmo is ignored" if self.holding else "following the gizmo")
