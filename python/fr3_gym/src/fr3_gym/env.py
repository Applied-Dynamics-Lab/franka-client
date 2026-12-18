"""`FR3Env`: the real FR3 as a gymnasium environment, at a fixed rate.

    robot = Robot(namespace="fr3")
    env = FR3Env(robot, ReachTask())
    obs, info = env.reset()
    while True:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        if terminated or truncated:
            break
    env.close()

`step()` publishes the target, waits for the next tick, then reads the arm from the latest
``FrankaRobotState`` (one message: joint state, flange pose and wrench estimate of the same
instant). The reward is always 0: episodes are scored offline from the log.

The controller (``osc_controller``) tracks a point on the hand: the Desk end effector (read
from ``F_T_EE``), or the fingertip once the server's ``ee_offset`` is set
(``controller_point_in_flange=tip_in_flange``). The env converts the task's fingertip target to
a target for that point, with the flange orientation held where it was at reset.

Feedforward force: a task whose ``sends_force`` is True returns a `Command` with a force (base
frame, applied by the robot at the fingertip); the env publishes it with each pose on
``target_wrench``, with the moment that makes the net moment about the fingertip zero, capped at
``SafetyLimits.max_feedforward_force``. ``osc_controller`` needs ``feedforward.wrench: true``.
Whenever an episode ends (abort, truncation, `end_episode`, `close`), a zero force is published
first: ``Robot.set_target_streaming(False)`` resumes republishing the last wrench sent.

Episode procedure with a start away from ``start_q`` (e.g. in front of a block)::

    env.move_to_start()                     # start_q, controller, orientation held
    env.move_fingertip(above); env.move_fingertip(start)   # setpoint walked, no force
    env.tare()                              # wrench bias at rest, subtracted from then on
    obs, info = env.reset(options={"in_place": True})       # the episode starts here
    ...                                     # env.step(...) until done, or env.end_episode()
    env.move_fingertip(away)                # retreat

``dry_run=True`` (shadow mode) runs the same loop on the live state without moving, switching or
publishing anything.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from .block import BlockReader, missing_log_values
from .clock import FixedRateClock
from .gcstats import GcMonitor, GcPause
from .safety import SafetyLimits, SafetyMonitor
from .state import DEFAULT_TIP_IN_FLANGE, DEFAULT_WRENCH_SIGN, Snapshot, controller_target, snapshot_from_state
from .task import Task, as_command


class EpisodeAborted(RuntimeError):
    """`step()` after the episode was aborted by a safety check."""


def _arm_client_pose(position: NDArray, orientation: Rotation):
    from arm_client.robot import Pose  # the ROS stack is only imported on the robot

    return Pose(position, orientation)


class FR3Env(gym.Env):
    """The FR3 running one `Task`.

    Args:
        robot: an ``arm_client.robot.Robot`` (or an object with the same methods, tests).
        task: the task.
        controller: controller the episode runs on.
        tip_in_flange: `(3,)` fingertip centre in the flange frame (measured).
        controller_point_in_flange: point the controller tracks, in the flange frame; None reads
            the Desk end effector from ``F_T_EE``.
        wrench_sign: factor from ``O_F_ext_hat_K`` to the wrench on the hand.
        limits: client-side safety limits.
        recording: an ``arm_client.recording.Recording`` (e.g. from ``robot.record()``) to log the
            ``step`` and ``task`` streams to, or None.
        dry_run: shadow mode, nothing is commanded.
        wait_state_timeout: longest wait for a fresh robot state at reset [s].
        gc_during_episode: Python's garbage collector during an episode (`gcstats.GcPause`):
            ``"on"`` as usual, ``"freeze"`` (the objects of the setup no longer scanned) or
            ``"off"``. A collection stops every thread: a full one takes ~50-150 ms on the client. Either way, ``gc_ms`` / ``gc_gen`` on the
            ``obs`` stream give the collections since the previous step.
        camera: an ``arm_client.perception.Camera`` running a ``BlockTracker``, started (e.g.
            ``make_block_camera()``); its block goes into ``snapshot.block``, the logs and
            ``info``. Required by a task with ``observes_block``.
        pivot_y: fixed slip reference [m]; None: the pivot edge measured at each reset.
        wait_block_timeout: longest wait at reset for the camera to see the block [s].
        now, sleep: time source and sleep (tests).
        pose_factory: builds the published pose from `(position, Rotation)` (tests).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        robot,
        task: Task,
        controller: str = "osc_controller",
        tip_in_flange=DEFAULT_TIP_IN_FLANGE,
        controller_point_in_flange=None,
        wrench_sign: float = DEFAULT_WRENCH_SIGN,
        limits: SafetyLimits | None = None,
        recording=None,
        dry_run: bool = False,
        wait_state_timeout: float = 1.0,
        camera=None,
        pivot_y: float | None = None,
        wait_block_timeout: float = 2.0,
        now: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        gc_during_episode: str = "on",
        pose_factory: Callable[[NDArray, Rotation], Any] = _arm_client_pose,
    ) -> None:
        self.robot = robot
        self.task = task
        self.controller = controller
        self.tip_in_flange = np.asarray(tip_in_flange, dtype=float)
        self.controller_point_in_flange = None if controller_point_in_flange is None else np.asarray(controller_point_in_flange, dtype=float)
        self.wrench_sign = wrench_sign
        self.safety = SafetyMonitor(limits)
        self.recording = recording
        self.dry_run = dry_run
        self.wait_state_timeout = wait_state_timeout
        self._now = now
        self._sleep = sleep
        self._pose_factory = pose_factory
        self.clock = FixedRateClock(1.0 / task.rate, now=now, sleep=sleep)
        self.gc_during_episode = gc_during_episode
        self._gc_monitor = GcMonitor.instance()
        self._gc_pause = GcPause(gc_during_episode)
        if task.observes_block and camera is None:
            raise ValueError(f"{type(task).__name__} observes the block: pass camera= (arm_client.perception.make_block_camera)")
        self.block_reader = BlockReader(camera, pivot_y=pivot_y, now=now) if camera is not None else None
        self.wait_block_timeout = wait_block_timeout

        self.observation_space = task.observation_space
        self.action_space = task.action_space

        self.snapshot: Snapshot | None = None
        self.target: NDArray | None = None
        self.force = np.zeros(3)  # feedforward force sent with the current target (base frame)
        self.wrench_tare = np.zeros(6)  # subtracted from the flange wrench (flange frame), see tare()
        self._held = False  # the controller holds the arm, orientation fixed (move_to_start / reset)
        self._R_hold: NDArray | None = None
        self._EE_rotation_in_flange: NDArray | None = None
        self._point_in_flange: NDArray | None = None
        self.steps = 0
        self.abort_reason: str | None = None
        self._running = False

    # -- state ------------------------------------------------------------------------------------

    def read_state(self) -> Snapshot:
        """The arm now, from the latest ``FrankaRobotState``."""
        msg, received = self.robot.franka_robot_state
        snapshot = snapshot_from_state(
            msg,
            received,
            tip_in_flange=self.tip_in_flange,
            wrench_sign=self.wrench_sign,
            joint_names=list(self.robot.config.joint_names),
        )
        if np.any(self.wrench_tare):
            snapshot.extra["wrench_flange_raw"] = snapshot.wrench_flange
            snapshot.wrench_flange = snapshot.wrench_flange - self.wrench_tare
            snapshot.force_base = snapshot.T_flange[:3, :3] @ snapshot.wrench_flange[:3]
        if self.block_reader is not None:
            snapshot.block = self.block_reader.read(self._now())
        return snapshot

    def _wait_fresh_state(self, after: float) -> Snapshot:
        deadline = self._now() + self.wait_state_timeout
        while True:
            try:
                snapshot = self.read_state()
                if snapshot.received > after:
                    return snapshot
            except RuntimeError:
                pass
            if self._now() > deadline:
                raise TimeoutError(f"No FrankaRobotState within {self.wait_state_timeout} s (is franka_robot_state_broadcaster running, hw_type:=real?)")
            self._sleep(0.001)

    def wait_for_state(self, timeout: float = 2.0) -> Snapshot:
        """Wait until a ``FrankaRobotState`` arrives (the broadcaster runs only with ``hw_type:=real``)."""
        old, self.wait_state_timeout = self.wait_state_timeout, timeout
        try:
            return self._wait_fresh_state(after=-np.inf)
        finally:
            self.wait_state_timeout = old

    @property
    def t(self) -> float:
        """Episode time [s]: steps x period (the schedule, not the wall clock)."""
        return self.steps * self.clock.period

    # -- gym API ----------------------------------------------------------------------------------

    def move_to_start(self) -> Snapshot:
        """Move to the task's ``start_q`` (joint trajectory), switch to the controller and hold there.

        The flange orientation at arrival is held from then on. Ends a running episode first.
        """
        if self._running:
            self.end_episode("move_to_start")
        if not self.dry_run:
            self.robot.set_target_streaming(False)
            self.robot.move_to_joints(np.asarray(self.task.start_q, dtype=float))
            self.robot.controller_switcher_client.switch_controller(self.controller)
        snapshot = self._wait_fresh_state(after=self._now())
        self._hold_orientation(snapshot)
        self.snapshot = snapshot
        self.target = snapshot.fingertip.copy()
        self.force = np.zeros(3)
        if not self.dry_run:
            self.robot.set_target_streaming(True)
            self._publish(self.target, self.force)
        self._held = True
        return snapshot

    def move_fingertip(self, goal, speed: float = 0.05, settle: float = 0.5) -> Snapshot:
        """Walk the fingertip target in a straight line to `goal` (base frame) at `speed` [m/s], no force.

        At the task's rate, then `settle` s holding `goal`. Between episodes only (start, retreat),
        after `move_to_start` or an episode. The workspace box is not applied (the start pose may
        be outside the policy's box); the state checks are, and raise `EpisodeAborted` (arm held).
        Dry run: nothing moves, returns the state.
        """
        if self._running:
            raise RuntimeError("move_fingertip() during an episode: end_episode() first")
        if not self._held:
            raise RuntimeError("move_to_start() before move_fingertip()")
        goal = np.asarray(goal, dtype=float)
        if goal.shape != (3,) or not np.all(np.isfinite(goal)):
            raise ValueError(f"invalid fingertip goal {goal}")
        if self.dry_run:
            self.snapshot = self.read_state()
            return self.snapshot
        clock = FixedRateClock(self.clock.period, now=self._now, sleep=self._sleep)
        step = speed * clock.period
        target = self.target.copy()
        self.force = np.zeros(3)
        n_settle = int(round(settle / clock.period))
        clock.start()
        while True:
            d = goal - target
            dist = float(np.linalg.norm(d))
            if dist > 1e-9:
                target = target + d * min(1.0, step / dist)
            elif n_settle <= 0:
                break
            else:
                n_settle -= 1
            self.target = target
            self._publish(target, self.force)
            clock.wait()
            snapshot = self.read_state()
            self.snapshot = snapshot
            reason = self.safety.check_state(snapshot, self._now())
            if reason is not None:
                self._hold_here()
                raise EpisodeAborted(f"move_fingertip stopped: {reason}")
        return self.snapshot

    def tare(self, duration: float = 1.0) -> NDArray:
        """Measure the flange wrench at rest for `duration` s and subtract it from then on.

        Removes the tool's weight and the estimate's bias, for the orientation held (do it at the
        episode's start pose, arm still, nothing touching). Returns the tare `(6,)` (flange frame).
        """
        if self._running:
            raise RuntimeError("tare() during an episode")
        self.wrench_tare = np.zeros(6)
        clock = FixedRateClock(self.clock.period, now=self._now, sleep=self._sleep)
        clock.start()
        samples = []
        for _ in range(max(1, int(round(duration / clock.period)))):
            clock.wait()
            snapshot = self.read_state()
            reason = self.safety.check_state(snapshot, self._now(), check_force=False)  # the force is what is measured
            if reason is not None:
                raise EpisodeAborted(f"tare stopped: {reason}")
            samples.append(snapshot.wrench_flange)
        self.wrench_tare = np.mean(samples, axis=0)
        if self.recording is not None:
            self.recording.log("event", {"label": "tare", "wrench_tare": self.wrench_tare, "std": np.std(samples, axis=0)})
        return self.wrench_tare.copy()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Start an episode: move to ``start_q``, switch to the controller and hold, then start the clock.

        ``options={"in_place": True}`` starts it where the arm is held now (after `move_to_start`,
        `move_fingertip`, `tare`). Other options go to the task's `reset`.
        """
        super().reset(seed=seed)
        options = dict(options or {})
        in_place = options.pop("in_place", False)
        if self._running:
            self.end_episode("reset")
        self.abort_reason = None
        self.steps = 0
        if in_place:
            if not (self._held or self.dry_run):
                raise RuntimeError("reset(in_place=True) needs the arm held: move_to_start() first")
            snapshot = self._wait_fresh_state(after=self._now())
            if self._R_hold is None:  # dry run without move_to_start
                self._hold_orientation(snapshot)
        else:
            snapshot = self.move_to_start()
        if self.block_reader is not None:
            try:
                block = self.block_reader.wait_visible(self.wait_block_timeout, sleep=self._sleep)
                self.block_reader.set_reference(None if self.block_reader.fixed_pivot_y is not None else block.edge_y)
            except TimeoutError:
                if self.task.observes_block:
                    raise
                print(f"[fr3_gym] camera: block not seen within {self.wait_block_timeout:.1f} s at reset (logged as NaN)")
            snapshot.block = self.block_reader.read(self._now())

        self.target = np.asarray(self.task.reset(snapshot, options or None), dtype=float)
        self.force = np.zeros(3)
        self.snapshot = snapshot
        if not self.dry_run:
            self.robot.set_target_streaming(True)
            self._publish(self.target, self.force)
        self._held = True
        self._running = True
        self._gc_pause.pause()  # "freeze" / "off": a full collection now, none during the episode
        self._gc_monitor.take()  # count from the episode's start
        self.clock.start()
        obs = self.task.observe(snapshot, self.target, 0.0)
        if self.recording is not None:
            self.recording.log("event", {"label": "reset", "fingertip": snapshot.fingertip})
        return obs, self._info(snapshot, lateness=0.0, t_sent=0.0)

    def step(self, action, log: dict[str, Any] | None = None):
        """Send the task's command for `action`, wait for the next tick, read the arm.

        Args:
            action: the task's action.
            log: extra values logged on the ``action`` stream with this step (e.g. the policy's
                observation and output); same keys and shapes at every step.
        """
        if not self._running:
            if self.abort_reason is not None:
                raise EpisodeAborted(f"Episode aborted: {self.abort_reason}; reset() first")
            raise RuntimeError("reset() before step()")
        snapshot = self.snapshot
        t_sent = self.t
        command = as_command(self.task.target(action, snapshot, self.target, t_sent))
        reason = self.safety.check_target(command.target, None if self.dry_run else snapshot.fingertip)
        if reason is None:
            self.target = command.target
            self.force = np.zeros(3) if command.force is None else self.safety.cap_force(command.force)
            if not self.dry_run:
                self._publish(self.target, self.force)

        lateness = self.clock.wait()
        self.steps += 1
        snapshot = self.read_state()
        self.snapshot = snapshot
        reason = reason or self.safety.check_state(snapshot, self._now()) or self.safety.check_timing(lateness, self.clock.period)
        if reason is None and self.task.observes_block:
            reason = self.safety.check_block(snapshot.block)
        if reason is not None:
            self.abort(reason)

        obs = self.task.observe(snapshot, self.target, self.t)
        terminated = self.abort_reason is not None or self.task.terminated(snapshot, self.t)
        truncated = not terminated and self.t >= self.task.episode_time - 1e-9
        self._log(snapshot, action, lateness, t_sent, log)
        if (terminated or truncated) and self._running:
            self.end_episode("terminated" if terminated else "truncated")
        return obs, 0.0, terminated, truncated, self._info(snapshot, lateness, t_sent)

    def abort(self, reason: str) -> None:
        """Stop commanding: hold the fingertip where it is now, no force, and end the episode."""
        self.abort_reason = reason
        self._running = False
        self._hold_here()
        self._gc_pause.resume()
        if self.recording is not None:
            self.recording.log("event", {"label": "abort", "reason": reason, "t": self.t})
        print(f"[fr3_gym] episode aborted at t={self.t:.2f} s: {reason}")

    def end_episode(self, label: str = "end") -> None:
        """End the episode (e.g. the caller's success check): keep the target, zero the force."""
        self._running = False
        if self.force.any():
            self.force = np.zeros(3)
            if not self.dry_run and self.target is not None:
                self._publish(self.target, self.force)
        self._gc_pause.resume()  # after the force is zeroed: the collection may take a while
        if self.recording is not None:
            self.recording.log("event", {"label": label, "t": self.t})

    def close(self) -> None:
        if self._running:
            self.end_episode("close")
        self._gc_pause.resume()
        if not self.dry_run:
            if self.task.sends_force:
                self.robot.publish_target(force=np.zeros(3), torque=np.zeros(3))
            self.robot.set_target_streaming(False)
        self._held = False

    # -- helpers ----------------------------------------------------------------------------------

    def controller_pose(self, fingertip_target: NDArray) -> tuple[NDArray, Rotation]:
        """Pose to send so the fingertip goes to `fingertip_target` with the held orientation."""
        position = controller_target(fingertip_target, self._R_hold, self.tip_in_flange, self._point_in_flange)
        return position, Rotation.from_matrix(self._R_hold @ self._EE_rotation_in_flange)

    def feedforward_torque(self, force: NDArray) -> NDArray:
        """Moment to send with `force` so the net moment about the fingertip is zero.

        The controller applies the wrench at the point it tracks; the force acts at the fingertip
        in the sim. Zero once the controller tracks the fingertip (``ee_offset``).
        """
        lever = self._R_hold @ (self.tip_in_flange - self._point_in_flange)  # tracked point -> fingertip
        return np.cross(lever, force)

    def _publish(self, fingertip_target: NDArray, force: NDArray | None = None) -> None:
        position, orientation = self.controller_pose(fingertip_target)
        pose = self._pose_factory(position, orientation)
        if self.task.sends_force:
            force = np.zeros(3) if force is None else force
            self.robot.publish_target(pose=pose, force=force, torque=self.feedforward_torque(force))
        else:
            self.robot.publish_target(pose=pose)

    def _hold_orientation(self, snapshot: Snapshot) -> None:
        self._R_hold = snapshot.T_flange[:3, :3].copy()
        self._EE_rotation_in_flange = snapshot.F_T_EE[:3, :3].copy()
        self._point_in_flange = snapshot.F_T_EE[:3, 3].copy() if self.controller_point_in_flange is None else self.controller_point_in_flange

    def _hold_here(self) -> None:
        """Target = the fingertip now, no force."""
        self.force = np.zeros(3)
        if self.snapshot is not None and self._R_hold is not None:
            self.target = self.snapshot.fingertip.copy()
            if not self.dry_run:
                self._publish(self.target, self.force)

    def _info(self, snapshot: Snapshot, lateness: float, t_sent: float) -> dict[str, Any]:
        return {
            "t": self.t,
            "lateness": lateness,
            "state_age": self._now() - snapshot.received,
            "abort": self.abort_reason,
            "target": self.target.copy(),
            "force": self.force.copy(),
            "fingertip": snapshot.fingertip.copy(),
            "force_norm": snapshot.force_norm,
            **self._block_info(snapshot),
            **self.task.info(snapshot, self.target, t_sent),
        }

    def _block_log(self, snapshot: Snapshot) -> dict[str, Any]:
        if self.block_reader is None:
            return {}
        return snapshot.block.log_values() if snapshot.block is not None else missing_log_values()

    @staticmethod
    def _block_info(snapshot: Snapshot) -> dict[str, Any]:
        block = snapshot.block
        if block is None:
            return {}
        return {"block_visible": block.visible, "block_age": block.age, "tilt": block.tilt, "slip": block.slip}

    def _log(self, snapshot: Snapshot, action, lateness: float, t_sent: float, extra: dict | None = None) -> None:
        """One sample per step on ``action`` (what was sent) and ``obs`` (the state that followed).

        Same layout as contact_lab's ``run_episode`` logs, so robot and sim runs load the same way
        (e.g. ``reach_test.py --compare sim <robot run>``).
        """
        gc_ms, gc_gen, _ = self._gc_monitor.take()  # collections since the previous step (they stop the loop)
        if self.recording is None:
            return
        sent = {"target": self.target, **self.task.info(snapshot, self.target, t_sent)}
        if self.task.sends_force:
            sent["force"] = self.force
        if action is not None and not isinstance(action, dict) and np.size(action) > 0:
            sent["policy_action"] = np.asarray(action, dtype=float)
        if extra:
            sent.update(extra)
        self.recording.log("action", sent)
        self.recording.log(
            "obs",
            {
                "fingertip": snapshot.fingertip,
                "joint_q": snapshot.q,
                "joint_qd": snapshot.dq,
                "flange_wrench": snapshot.wrench_flange,
                "force_norm": snapshot.force_norm,
                "lateness": lateness,
                "state_age": self._now() - snapshot.received,
                "gc_ms": gc_ms,
                "gc_gen": gc_gen,
                "state_stamp": snapshot.stamp,
                "command_success_rate": snapshot.command_success_rate,
                **self._block_log(snapshot),
            },
        )
