"""Joint friction per joint: Coulomb and viscous, for the server's friction compensation and the sim.

franka-server FRICTION_COMPENSATION_PLAN.md, step 1. One joint at a time, slow constant-velocity
sweeps forward and back around Q_READY under joint_trajectory_controller (the other joints held),
at several speeds, with the FrankaRobotState recorded. At the same q, the torque moving forward
minus the torque moving back is twice the friction (gravity and configuration terms cancel):

    (tau_fwd(q) - tau_back(q)) / 2 = f_c + f_v * v       ->  f_c, f_v from a line over the speeds

from the commanded torque ``tau_J_d`` (``desired_joint_state.effort``, what the controller has to
supply) and the measured link-side ``tau_J`` (``measured_joint_state.effort``), both reported.

    pixi run -e humble python experiments/reach_sim2real/friction_id.py              # sweeps, then the analysis
    pixi run -e humble python experiments/reach_sim2real/friction_id.py --analyze SESSION.json

Free air: before moving, the fingertip's lowest height over each sweep (model) is printed and the
script refuses sweeps that go below MIN_TIP_Z. Writes ``friction_id_<stamp>.yaml`` (and a figure)
next to the runs.

Server down (e.g. a libfranka reflex): no robot state for SERVER_GONE_S stops the current test
(joint and speed); restart the server and press Enter, and the test starts over from its move to
Q_READY. Its partial run is left on disk, listed as ``incomplete`` in the session, not analysed.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from arm_client.paths import data_dir
from experiment_logger import load_streams

# --- Parameters ---------------------------------------------------------------------------------
NAME = "friction_id"
Q_READY = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])
JOINTS = [0, 1, 2, 3, 4, 5, 6]
AMPLITUDE = [0.3, 0.15, 0.3, 0.2, 0.3, 0.3, 0.4]  # (rad) sweep half-range per joint around Q_READY
SPEEDS = [0.05, 0.1, 0.2]  # (rad/s) constant sweep speeds
CYCLES = 2  # forward-and-back cycles per speed
RAMP = 0.3  # (s) acceleration ramp at each reversal
MIN_TIP_Z = 0.25  # (m, base frame) refuse sweeps whose fingertip goes lower (set for your table)
TIP_IN_TCP = 0.05  # (m) fingertip beyond the hand TCP, along its z
RATE_HZ = 200.0  # (Hz) samples kept per second per stream, the robot state included (the fit is the
# same at 100, 200 and 1000 Hz, session 20261217_144849; 200 Hz: ~130 MB a session, 1 kHz ~660 MB)
NOTES = "joint friction identification: constant-velocity sweeps per joint"

HERE = Path(__file__).resolve().parent
DATA_DIR = data_dir("reach_sim2real", fallback=HERE / "data")
JOINT_NAMES = [f"fr3_joint{i + 1}" for i in range(7)]
STEADY_MARGIN = 0.1  # (s) after a ramp before the speed counts as constant
SERVER_GONE_S = 1.0  # (s) no FrankaRobotState for this long: the server is down
SERVER_BACK_TIMEOUT = 30.0  # (s) wait this long for the robot state after Enter, then ask again


class ServerDown(RuntimeError):
    """The server stopped publishing the robot state."""


def state_age(robot) -> float:
    """Seconds since the last FrankaRobotState (inf if none yet)."""
    try:
        _, received = robot.franka_robot_state
    except RuntimeError:
        return float("inf")
    return time.monotonic() - received


def guarded(robot, what: str, fn):
    """Run `fn()` (blocking robot calls) while watching the robot state; `ServerDown` if it stops.

    The robot's blocking calls (controller switch, trajectory action) wait without a timeout, so a
    dead server would hang them: they run in a daemon thread, left behind if the server dies.
    """
    box = {}

    def target():
        try:
            box["result"] = fn()
        except BaseException as e:  # noqa: BLE001 - re-raised in the caller's thread
            box["error"] = e

    worker = threading.Thread(target=target, name=f"friction_id: {what}", daemon=True)
    worker.start()
    while worker.is_alive():
        worker.join(0.1)
        if worker.is_alive() and state_age(robot) > SERVER_GONE_S:
            raise ServerDown(f"{what}: no robot state for {SERVER_GONE_S:g} s")
    if "error" in box:
        time.sleep(2 * SERVER_GONE_S)  # an error from a server going down: let the state go stale
        if state_age(robot) > SERVER_GONE_S:
            raise ServerDown(f"{what}: {box['error']!r}, no robot state since") from box["error"]
        raise box["error"]
    return box.get("result")


def wait_for_server(robot, reason: str) -> None:
    """Tell the user the server is down; on Enter, wait for the robot state to come back.

    The targets are cleared first: they are seeded again from the first state after the restart,
    so no target from before the stop reaches the restarted controllers.
    """
    robot.reset_targets()
    print(f"\n*** SERVER DOWN ({reason}). The current test stopped; it will be redone from the start.")
    while True:
        input(
            "Restart the server (check the arm and its surroundings), then press Enter to redo the test, Ctrl-C to stop. "
        )
        deadline = time.monotonic() + SERVER_BACK_TIMEOUT
        while state_age(robot) > SERVER_GONE_S and time.monotonic() < deadline:
            time.sleep(0.1)
        if state_age(robot) <= SERVER_GONE_S:
            time.sleep(1.0)  # the other state topics (pose, joints) follow the robot state
            robot.wait_until_ready(timeout=10.0)
            print("Robot state is back.")
            return
        print(f"No robot state after {SERVER_BACK_TIMEOUT:g} s: is the server running?")


def sweep_profile(q0: float, amplitude: float, speed: float, cycles: int, ramp: float = RAMP, dt: float = 0.01):
    """`(t, q, qd)` of one joint: from q0 out to q0 + A, then `cycles` x (to q0 - A, to q0 + A), back to q0,
    at constant `speed` with linear speed ramps of `ramp` s at each reversal (trapezoidal velocity)."""
    waypoints = [q0, q0 + amplitude] + [q0 - amplitude, q0 + amplitude] * cycles + [q0]
    accel = speed / ramp
    t_out, q_out, v_out = [0.0], [q0], [0.0]
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        dist, sign = abs(b - a), np.sign(b - a)
        t_ramp = ramp if dist >= speed * ramp else np.sqrt(dist / accel)  # triangle if too short
        v_peak = accel * t_ramp
        t_flat = (dist - v_peak * t_ramp) / v_peak
        duration = 2 * t_ramp + t_flat
        taus = [tau for tau in np.arange(dt, duration, dt) if tau < duration - 1e-6] + [duration]
        start = t_out[-1]
        for tau in taus:
            if tau < t_ramp:
                v, s = accel * tau, 0.5 * accel * tau**2
            elif tau < t_ramp + t_flat:
                v, s = v_peak, 0.5 * v_peak * t_ramp + v_peak * (tau - t_ramp)
            else:
                r = duration - tau
                v, s = accel * r, dist - 0.5 * accel * r**2
            t_out.append(start + tau)
            q_out.append(a + sign * s)
            v_out.append(sign * v)
    return np.array(t_out), np.array(q_out), np.array(v_out)


def tip_heights(kin, joint: int, amplitude: float) -> tuple[float, float]:
    """Lowest and highest fingertip z [m] over a sweep of `joint` (model)."""
    zs = []
    for value in np.linspace(-amplitude, amplitude, 31):
        q = Q_READY.copy()
        q[joint] += value
        p, R = kin.fk(q)
        zs.append((p + TIP_IN_TCP * R.as_matrix()[:, 2])[2])
    return float(min(zs)), float(max(zs))


def run_sweeps(args) -> Path:
    from arm_client.planning.kinematics import FR3Kinematics
    from arm_client.planning.types import PlannedJointTrajectory
    from arm_client.recording import RecordingConfig
    from arm_client.robot import Robot
    from arm_client.robot_config import FR3Config

    kin = FR3Kinematics()
    plans = []
    for j in JOINTS:
        a = AMPLITUDE[j]
        low, high = tip_heights(kin, j, a)
        lo_q, hi_q = Q_READY.copy(), Q_READY.copy()
        lo_q[j] -= a
        hi_q[j] += a
        bad = kin.limit_violations(lo_q, 0.05) + kin.limit_violations(hi_q, 0.05)
        status = (
            "ok" if low >= MIN_TIP_Z and not bad else f"SKIPPED ({'tip below MIN_TIP_Z' if low < MIN_TIP_Z else bad})"
        )
        print(f"joint {j + 1}: +-{a:.2f} rad, fingertip z {low:.3f}..{high:.3f} m  {status}")
        if status == "ok":
            plans.append(j)
    duration = sum(sweep_profile(0.0, AMPLITUDE[j], v, CYCLES)[0][-1] + 3.0 for j in plans for v in SPEEDS)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_file = DATA_DIR / f"session_{NAME}_{stamp}.json"
    session = {"experiment": NAME, "notes": NOTES, "runs": [], "incomplete": []}

    def save_session() -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        session_file.write_text(json.dumps(session, indent=2))

    def one_test(j: int, v: float) -> Path:
        """Move to Q_READY, then the recorded sweep of joint `j` at speed `v`; the run's directory."""
        guarded(robot, "move to Q_READY", lambda: robot.move_to_joints(Q_READY))
        t, qj, vj = sweep_profile(Q_READY[j], AMPLITUDE[j], v, CYCLES)
        positions = np.tile(Q_READY, (len(t), 1))
        velocities = np.zeros_like(positions)
        positions[:, j], velocities[:, j] = qj, vj
        traj = PlannedJointTrajectory(
            joint_names=JOINT_NAMES,
            time_from_start=t.tolist(),
            joint_positions=positions,
            joint_velocities=velocities,
            joint_accelerations=np.full_like(positions, np.nan),
        )
        run_name = f"{NAME}_j{j + 1}_{v:g}_{stamp}"
        meta = {
            "experiment": NAME,
            "joint": j,
            "speed": v,
            "amplitude": AMPLITUDE[j],
            "q0": Q_READY.tolist(),
            "cycles": CYCLES,
            "ramp": RAMP,
        }
        recording = guarded(  # reads the active controller from the server
            robot,
            "start the recording",
            lambda: robot.record(run_name, output_dir=DATA_DIR, notes=NOTES, metadata=meta),
        )
        try:
            with recording as run:
                run.log("event", {"label": "sweep"})
                guarded(
                    robot, f"sweep j{j + 1} {v:g} rad/s", lambda: robot.follow_joint_trajectory(traj, blocking=True)
                )
        except ServerDown:
            if recording.run_dir is not None:
                session["incomplete"].append(recording.run_dir.name)
                save_session()
                print(f"incomplete run, not analysed: {recording.run_dir}")
            raise
        return run.run_dir

    def until_done(label: str, fn):
        """`fn()` again from the start after each server stop, until it completes."""
        while True:
            try:
                return fn()
            except ServerDown as e:
                wait_for_server(robot, str(e))
                print(f"redoing: {label}")

    recording_config = RecordingConfig(rate_hz=RATE_HZ, robot_state=True, robot_state_rate_hz=RATE_HZ)
    robot = Robot(namespace="fr3", robot_config=FR3Config(recording=recording_config))
    robot.wait_until_ready()
    if not args.yes:
        input(
            f"{len(plans)} joints x {len(SPEEDS)} speeds, ~{duration / 60:.1f} min, joint_trajectory_controller, "
            "starting with a joint move to Q_READY. Free air around the arm. Enter to start, Ctrl-C to cancel. "
        )
    try:
        if state_age(robot) > SERVER_GONE_S:
            wait_for_server(robot, "no robot state at the start")
        for j in plans:
            for v in SPEEDS:
                run_dir = until_done(f"j{j + 1} {v:g} rad/s", lambda: one_test(j, v))  # noqa: B023 - called at once
                session["runs"].append(run_dir.name)
                save_session()
                print(f"j{j + 1} {v:g} rad/s -> {run_dir}")
        until_done("move to Q_READY", lambda: guarded(robot, "move to Q_READY", lambda: robot.move_to_joints(Q_READY)))
    finally:
        robot.shutdown()
    return session_file


# -- analysis -----------------------------------------------------------------------------------------


def half_difference(q, dq, tau, speed: float, bins: int = 40):
    """Mean torque moving forward and back on a common q grid, at constant speed only;
    returns `(q_grid, (tau_fwd - tau_back) / 2)` where both directions have samples."""
    fwd = dq > 0.98 * speed  # the constant-speed part only (the ramps would bias the viscous term)
    back = dq < -0.98 * speed
    if fwd.sum() < 10 or back.sum() < 10:
        return np.array([]), np.array([])
    lo, hi = max(q[fwd].min(), q[back].min()), min(q[fwd].max(), q[back].max())
    edges = np.linspace(lo, hi, bins + 1)
    grid, half = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        f = fwd & (q >= a) & (q < b)
        r = back & (q >= a) & (q < b)
        if f.sum() >= 2 and r.sum() >= 2:
            grid.append(0.5 * (a + b))
            half.append(0.5 * (tau[f].mean() - tau[r].mean()))
    return np.array(grid), np.array(half)


def analyze(session_file) -> dict:
    session_file = Path(session_file)
    runs = [session_file.parent / n for n in json.loads(session_file.read_text())["runs"]]
    per_joint: dict[int, list] = {}
    for run_dir in runs:
        meta = json.loads((run_dir / "metadata.json").read_text())
        rs = load_streams(run_dir)["robot_state"].sort_values("ts")
        j, v = int(meta["joint"]), float(meta["speed"])
        q = rs[f"measured_joint_state.position_{j}"].to_numpy(float)
        dq = rs[f"measured_joint_state.velocity_{j}"].to_numpy(float)
        row = {"speed": v}
        for key, column in (("tau_d", "desired_joint_state.effort"), ("tau", "measured_joint_state.effort")):
            grid, half = half_difference(q, dq, rs[f"{column}_{j}"].to_numpy(float), v)
            row[key] = float(np.median(half)) if len(half) else np.nan
            row[key + "_spread"] = float(np.std(half)) if len(half) else np.nan
        per_joint.setdefault(j, []).append(row)
    result = {"coulomb": {}, "viscous": {}, "per_speed": {}}
    for key in ("tau_d", "tau"):
        coulomb, viscous = [0.0] * 7, [0.0] * 7
        for j, rows in per_joint.items():
            v = np.array([r["speed"] for r in rows])
            f = np.array([r[key] for r in rows])
            ok = np.isfinite(f)
            if ok.sum() >= 2:
                slope, intercept = np.polyfit(v[ok], f[ok], 1)
                coulomb[j], viscous[j] = float(intercept), float(slope)
            elif ok.sum() == 1:
                coulomb[j] = float(f[ok][0])
        result["coulomb"][key] = [round(c, 4) for c in coulomb]
        result["viscous"][key] = [round(c, 4) for c in viscous]
    result["per_speed"] = {f"j{j + 1}": rows for j, rows in sorted(per_joint.items())}
    out = session_file.with_name(session_file.stem.replace("session_", "") + ".yaml")
    out.write_text(yaml.safe_dump(result, sort_keys=False))
    print(yaml.safe_dump({"coulomb": result["coulomb"], "viscous": result["viscous"]}, sort_keys=False))
    print(f"-> {out}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-y", "--yes", action="store_true", help="do not ask before moving")
    ap.add_argument("--analyze", metavar="SESSION", help="only analyse a recorded session")
    args = ap.parse_args()
    session_file = Path(args.analyze) if args.analyze else run_sweeps(args)
    analyze(session_file)


if __name__ == "__main__":
    main()
