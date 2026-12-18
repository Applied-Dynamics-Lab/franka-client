"""Shared by the reach sim2real experiments: conditions, the episode, recording, session file.

Each experiment script (``r1_baseline.py``, ...) sets its conditions at the top and calls
`run_study`. Every condition runs its repetitions; each repetition is one run in
``$FRANKA_DATA_DIR/reach_sim2real/`` (never overwritten), summarized when it ends, and listed in
the session file of the invocation. A run's metadata holds what its sim counterpart needs
(adl-python ``projects/nonprehensile/deploy/reach_counterpart.py <run>``):

- ``reach``: the programme (``segments``, ``start_q``, ``control_rate``, ``tip_in_flange``);
- ``osc``: the controller settings read back from ``osc_controller`` (stiffness, damping ratio,
  null space, friction compensation when the server has it).

Command line, the same for every script::

    --dry-run       shadow mode: read and log, nothing moves (see FR3Env)
    --yes           do not ask before moving
    --only NAME     only these conditions (repeatable)
    --reps N        repetitions per condition (default: the script's)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from analysis import friction_check, summarize
from arm_client.paths import data_dir
from arm_client.recording import RecordedTopic
from fr3_gym import FR3Env, SafetyLimits
from fr3_gym.state import DEFAULT_TIP_IN_FLANGE
from fr3_gym.task import Q_READY
from fr3_gym.tasks import ReachTask, Segment
from sensor_msgs.msg import JointState

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA_DIR = data_dir("reach_sim2real", fallback=HERE / "data")

CONTROLLER = "osc_controller"
OSC_PRESET = REPO / "configs" / "controllers" / "osc" / "pivot.yaml"  # contact_lab's FingertipOSC
FRICTION_PRESET = REPO / "configs" / "controllers" / "osc" / "friction.yaml"  # identified, friction_id.py
FRICTION_TOPIC = "/fr3/osc/friction_torque"  # the compensation (effort) and its velocity reference (velocity)
TIP_IN_FLANGE = DEFAULT_TIP_IN_FLANGE  # hand TCP + 5 cm, as the sim
CONTROLLER_POINT_IN_FLANGE = None  # the Desk EE until the server's ee_offset is the fingertip
LIMITS = SafetyLimits(max_force=15.0)  # free space: any contact is unexpected
TIMING_ABORTS = ("loop", "robot state")  # the study goes on after these (R6 is about them)
# friction torque changing sign this often at rest: hunting, stop the study. One change per 0.3 s rest
# window is already ~3/s and happens on the step reversals (seen 0.3-2/s at every scale, R3 2026-12-18);
# hunting is tens per second
HUNTING_FLIPS_PER_S = 5.0
SERVER_GONE_S = 1.0  # (s) no robot state for this long after an abort: the server is down, stop

# osc_controller parameters read back into every run's metadata (and any friction.* the server has)
OSC_READBACK = [
    "gains.k_pos_x",
    "gains.k_pos_y",
    "gains.k_pos_z",
    "gains.k_rot_x",
    "gains.damping_ratio_pos",
    "gains.damping_ratio_rot",
    "nullspace.stiffness",
    "control.inertia_decoupling",
]


@dataclass
class Condition:
    """One condition of an experiment.

    Args:
        name: short label, in the run names.
        segments: the reach programme.
        osc: ``osc_controller`` parameters set on top of the preset for this condition
            (e.g. ``{"gains.damping_ratio_pos": 1.0}``); the preset is restored afterwards.
        start_tip: fingertip position [m, base frame] to start from (straight move from
            ``Q_READY`` first); None starts at ``Q_READY``'s fingertip.
        repetitions: runs of this condition.
        tail: time recorded after the programme ends [s].
        record_robot_state: also record the ``FrankaRobotState`` (every message, 1 kHz, with the
            separate recorder; 100 Hz in this process). Needed for the joint torques (friction).
        limits: safety limits for this condition (default `LIMITS`).
        gc_during_episode: Python's garbage collector during the episode (FR3Env): ``"on"``,
            ``"freeze"`` or ``"off"``.
        recorder: ``"process"`` records in a separate process (`robot.record`'s default),
            ``"in_process"`` on the robot's node, in the loop's process.
    """

    name: str
    segments: list[Segment]
    osc: dict = field(default_factory=dict)
    start_tip: tuple[float, float, float] | None = None
    repetitions: int = 1
    tail: float = 0.5
    record_robot_state: bool = True
    limits: SafetyLimits | None = None
    gc_during_episode: str = "freeze"  # R6 (2026-12-17): "on" stalls the loop 74 ms a minute, "freeze" never
    recorder: str = "process"

    @property
    def duration(self) -> float:
        return sum(s.duration for s in self.segments) + self.tail


def parse_args(description: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--dry-run", action="store_true", help="shadow mode: read and log, nothing moves")
    ap.add_argument("-y", "--yes", action="store_true", help="do not ask before moving")
    ap.add_argument("--only", action="append", help="only this condition (repeatable)")
    ap.add_argument("--reps", type=int, help="repetitions per condition (default: the script's)")
    return ap.parse_args()


def friction_compensation(scale: float | None = None) -> dict:
    """``osc`` overrides that switch the server's friction compensation on with the identified values
    (`FRICTION_PRESET`); `scale`: the fraction compensated, default the preset's."""
    import yaml

    params = yaml.safe_load(FRICTION_PRESET.read_text())
    params["friction.enabled"] = True
    if scale is not None:
        params["friction.scale"] = float(scale)
    return params


def uses_friction(condition: Condition) -> bool:
    return any(k.startswith("friction.") for k in condition.osc)


def load_preset(client) -> None:
    """The study's controller settings: `OSC_PRESET`, and the friction compensation off if the server
    has it (the preset does not mention it: reloading it would leave a previous condition's on)."""
    client.load_param_config(OSC_PRESET)
    if "friction.enabled" in set(client.list_parameters()):
        client.set_parameters([("friction.enabled", False)])


def osc_settings(robot) -> dict:
    """The controller settings in effect, for the metadata (None where unreadable)."""
    client = robot.osc_controller_parameters_client
    try:
        names = set(client.list_parameters())
    except Exception:  # noqa: BLE001 - recorded as unknown
        return {}
    wanted = [n for n in OSC_READBACK if n in names] + sorted(n for n in names if n.startswith("friction."))
    values = client.get_parameters(wanted) if wanted else []
    params = {n: _plain(v) for n, v in zip(wanted, values)}
    return {
        "stiffness": params.get("gains.k_pos_x"),
        "damping_ratio": params.get("gains.damping_ratio_pos"),
        "damping_ratio_rot": params.get("gains.damping_ratio_rot"),
        "null_stiffness": params.get("nullspace.stiffness"),
        "params": params,
    }


def _plain(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def server_gone(robot) -> bool:
    """No FrankaRobotState for `SERVER_GONE_S`: the server stopped (e.g. a libfranka reflex)."""
    time.sleep(0.2)
    try:
        _, received = robot.franka_robot_state
    except RuntimeError:
        return True
    return time.monotonic() - received > SERVER_GONE_S


def run_episode(robot, condition: Condition, run, dry_run: bool, **env_kwargs) -> dict:
    task = ReachTask(segments=condition.segments, start_q=Q_READY, tail=condition.tail)
    env = FR3Env(
        robot,
        task,
        controller=CONTROLLER,
        tip_in_flange=TIP_IN_FLANGE,
        controller_point_in_flange=CONTROLLER_POINT_IN_FLANGE,
        limits=condition.limits or LIMITS,
        recording=run,
        dry_run=dry_run,
        gc_during_episode=condition.gc_during_episode,
        **env_kwargs,
    )
    info = {"abort": None}
    try:
        env.wait_for_state()
        if condition.start_tip is None:
            env.reset()
        else:
            env.move_to_start()
            env.move_fingertip(condition.start_tip)
            env.reset(options={"in_place": True})
        while True:
            *_, terminated, truncated, info = env.step(env.action_space.sample())
            if terminated or truncated:
                break
    finally:
        env.close()
    return info


def run_study(name: str, conditions: list[Condition], notes: str, args: argparse.Namespace) -> Path | None:
    """Run every condition (or ``--only``), each ``repetitions`` times; returns the session file."""
    from arm_client.robot import Robot

    chosen = [c for c in conditions if not args.only or c.name in args.only]
    if not chosen:
        raise SystemExit(f"no condition among {[c.name for c in conditions]} matches --only {args.only}")
    reps = {c.name: args.reps or c.repetitions for c in chosen}
    total = sum(c.duration * reps[c.name] for c in chosen)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_file = DATA_DIR / f"session_{name}_{stamp}.json"
    session = {"experiment": name, "notes": notes, "dry_run": args.dry_run, "runs": []}

    robot = Robot(namespace="fr3")
    robot.wait_until_ready()
    if not args.dry_run and not args.yes:
        listing = ", ".join(f"{c.name} x{reps[c.name]}" for c in chosen)
        input(f"{name}: {listing} (~{total / 60:.1f} min of programme, plus moves to the start). Joint move to Q_READY first. Enter to start, Ctrl-C to cancel. ")
    client = robot.osc_controller_parameters_client
    if not args.dry_run and any(uses_friction(c) for c in chosen):
        if "friction.enabled" not in set(client.list_parameters()):
            robot.shutdown()
            raise SystemExit("friction compensation conditions need the server's friction.* parameters (franka-server feat/pivot-sim2real): not on the running osc_controller")
    try:
        for condition in chosen:
            if not args.dry_run:
                load_preset(client)
                if condition.osc:
                    client.set_parameters(list(condition.osc.items()))
                    time.sleep(0.2)
            osc = osc_settings(robot)
            for rep in range(reps[condition.name]):
                run_name = f"{name}_{condition.name}_{rep}_{stamp}"
                task_meta = ReachTask(segments=condition.segments, start_q=Q_READY).describe(TIP_IN_FLANGE)
                task_meta["start_tip"] = None if condition.start_tip is None else list(condition.start_tip)
                metadata = {
                    "task": "reach",
                    "experiment": name,
                    "condition": condition.name,
                    "repetition": rep,
                    "reach": task_meta,
                    "osc": osc,
                    "osc_preset": str(OSC_PRESET.relative_to(REPO)),
                    "osc_overrides": condition.osc,
                    "controller": CONTROLLER,
                    "tip_in_flange": list(TIP_IN_FLANGE),
                    "limits": (condition.limits or LIMITS).__dict__,
                    "dry_run": args.dry_run,
                    "gc_during_episode": condition.gc_during_episode,
                    "recorder": condition.recorder,
                }
                record = robot.record(
                    run_name,
                    output_dir=DATA_DIR,
                    notes=notes,
                    metadata=metadata,
                    robot_state=condition.record_robot_state,
                    process=condition.recorder == "process",
                    extra_topics=[RecordedTopic(FRICTION_TOPIC, JointState, "friction_torque")] if uses_friction(condition) else None,
                )
                with record as run:
                    info = run_episode(robot, condition, run, args.dry_run)
                session["runs"].append(run.run_dir.name)
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                session_file.write_text(json.dumps(session, indent=2))
                print(f"[{condition.name} {rep}] {run.summary()} -> {run.run_dir}")
                print(f"[{condition.name} {rep}] {summarize(run.run_dir)}")
                if uses_friction(condition) and not args.dry_run:
                    check = friction_check(run.run_dir)
                    print(f"[{condition.name} {rep}] friction: {check}")
                    flips = check["flips_per_s_rest"] or []
                    if flips and max(flips) > HUNTING_FLIPS_PER_S:
                        joint = int(np.argmax(flips)) + 1
                        raise SystemExit(
                            f"stopped: the friction compensation flips sign {max(flips):.1f} times/s at rest on j{joint} (hunting?); look at the run before raising the scale"
                        )
                if info.get("abort"):
                    print(f"[{condition.name} {rep}] aborted: {info['abort']}")
                    if server_gone(robot):
                        raise SystemExit(f"stopped: no robot state for {SERVER_GONE_S:.0f} s, the server is down (see its log)")
                    if not str(info["abort"]).startswith(TIMING_ABORTS):  # force, fault, refused target: look first
                        raise SystemExit("stopped: an abort other than timing; check the run before going on")
    finally:
        try:
            if not args.dry_run and not server_gone(robot):
                load_preset(client)
        finally:
            try:
                robot.shutdown()
            except Exception:  # noqa: BLE001 - Ctrl-C already shut rclpy down
                pass
    print(f"session: {session_file}")
    return session_file if session["runs"] else None
