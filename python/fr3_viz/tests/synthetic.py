"""Synthetic runs written as experiment_logger runs, with the layout of fr3_gym's reach runs."""

from __future__ import annotations

import numpy as np
from experiment_logger import ExperimentLogger, LoggingConfig
from fr3_gym.tasks.reach import ReachConfig, programme_target, reach_programme

RATE = 100.0
TAU = 0.05  # first-order lag of the synthetic fingertip [s]
Q0 = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
START = np.array([0.45, 0.0, 0.35])


def write_reach_run(
    out_dir,
    name: str,
    *,
    duration: float | None = None,
    stuck: float = 0.0,
    abort_at: float | None = None,
    robot: bool = True,
) -> str:
    """A reach programme followed by a first-order lag that stops `stuck` [m] short of each target
    along the move (a friction-like static error). Ends with ``truncated``, or ``abort`` at `abort_at`."""
    segments = reach_programme(ReachConfig())
    total = sum(s.duration for s in segments) if duration is None else duration
    meta = {"task": "reach", "reach_config": ReachConfig().__dict__, "notes": "synthetic"}
    if robot:
        meta["robot"] = {"q0": Q0.tolist()}
    logger = ExperimentLogger(LoggingConfig.to_file(str(out_dir), run_name=name), metadata=meta)
    logger.start()
    dt = 1.0 / RATE
    tip = START.copy()
    t0 = 2.0  # the episode starts after some pre-motion
    if robot:
        for k in range(int(t0 * 1000 / 10)):  # robot_state at 100 Hz from t=0
            q = Q0 + 0.01 * np.sin(k * 0.01)
            logger.log_sample("robot_state", {"measured_joint_state": {"position": q, "velocity": np.zeros(7)}}, timestamp_s=k * 0.01)
    logger.log_sample("event", {"label": "reset", "fingertip": START}, timestamp_s=t0 - 0.005)
    n = int(round(total * RATE))
    for k in range(n):
        t = k * dt
        if abort_at is not None and t >= abort_at:
            logger.log_sample("event", {"label": "abort", "reason": "synthetic abort", "t": t}, timestamp_s=t0 + t)
            break
        target, phase = programme_target(segments, START, t)
        logger.log_sample("action", {"target": target, "phase": phase}, timestamp_s=t0 + t)
        goal = target.copy()  # stiction along the axis furthest from its target only
        ax = int(np.argmax(np.abs(target - tip)))
        if abs(target[ax] - tip[ax]) > stuck:
            goal[ax] -= stuck * np.sign(target[ax] - tip[ax])
        tip = tip + (goal - tip) * (1.0 - np.exp(-dt / TAU))
        obs = {"fingertip": tip, "joint_q": Q0, "force_norm": 1.0, "lateness": 0.0, "state_age": 0.001, "command_success_rate": 1.0}
        logger.log_sample("obs", obs, timestamp_s=t0 + t + 0.001)
        if robot:
            logger.log_sample("robot_state", {"measured_joint_state": {"position": Q0, "velocity": np.zeros(7)}}, timestamp_s=t0 + t + 0.002)
    else:
        logger.log_sample("event", {"label": "truncated", "t": total}, timestamp_s=t0 + total)
    logger.stop()
    return str(logger.run_dir)


def write_pivot_run(out_dir, name: str, *, steps: int = 300, size=(0.08, 0.1, 0.03)) -> str:
    """A run as adl-python's ``run_fr3.py`` writes it (``TargetTask``): target and force actions,
    the block in ``obs`` (tilting to 90 deg), camera detections, ``summary.json``."""
    import json

    from scipy.spatial.transform import Rotation

    meta = {"runner": "run_fr3.py", "block_size_dwh": list(size), "robot": {"q0": Q0.tolist()}, "notes": "synthetic pivot"}
    logger = ExperimentLogger(LoggingConfig.to_file(str(out_dir), run_name=name), metadata=meta)
    logger.start()
    block0 = np.array([0.5, 0.0, 0.015])
    logger.log_sample("event", {"label": "reset", "fingertip": START}, timestamp_s=0.0)
    for k in range(steps):
        t = 0.01 * (k + 1)
        tilt = min(np.pi / 2, t)
        R = Rotation.from_rotvec([-tilt, 0.0, 0.0])
        target = START + np.array([0.0, 0.05 * t, -0.01 * t])
        force = np.array([0.0, 2.0, -3.0])
        logger.log_sample("action", {"target": target, "force": force, "policy_action": np.full(6, 0.1)}, timestamp_s=t)
        obs = {
            "fingertip": target + 0.001,
            "joint_q": Q0,
            "flange_wrench": np.r_[force, 0.0, 0.0, 0.0],
            "force_norm": np.linalg.norm(force),
            "lateness": 0.0,
            "state_age": 0.001,
            "command_success_rate": 1.0,
            "block_pos": block0,
            "block_quat": R.as_quat(),
            "tilt": tilt,
            "slip": 0.0,
            "block_visible": 1.0,
            "block_age": 0.03,
        }
        logger.log_sample("obs", obs, timestamp_s=t + 0.001)
        if k % 3 == 0:
            logger.log_sample("camera", {"stamp": t, "latency": 0.03, "detect_time": 0.004, "seq": k, "block_pos": block0 + 0.0005, "tilt": tilt}, timestamp_s=t)
    logger.log_sample("event", {"label": "success", "t": 0.01 * steps}, timestamp_s=0.01 * steps + 0.01)
    logger.stop()
    (logger.run_dir / "summary.json").write_text(json.dumps({"result": "success", "max_tilt_deg": 90.0, "steps": steps}))
    return str(logger.run_dir)
