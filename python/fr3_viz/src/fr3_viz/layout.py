"""The replay layout, built from what a run logged (stream and column names), for any task.

Recognized (fr3_gym ``FR3Env`` / contact_lab names), each giving its 3D items and plot tab when present:

| logged | shown |
|---|---|
| joints: ``robot_state`` ``measured_joint_state.*``, else ``obs.joint_q`` / ``joint_states`` | the robot in 3D, Joints tab |
| ``action.target``, ``obs.fingertip`` | target and fingertip in 3D, Position and Tracking error tabs (+ sim run) |
| ``action.force`` | commanded force arrow at the fingertip, Force tab |
| ``obs.force_norm``, ``obs.flange_wrench`` | Force tab |
| ``obs.block_*``, ``tilt``, ``slip``; ``camera`` stream | the block in 3D (size from ``metadata.block_size_dwh``), Block tab |
| ``obs.lateness``, ``state_age``, ``command_success_rate`` | Timing tab |
| ``ee_pose`` / ``target_pose`` | paths in 3D |
| anything else | a tab per stream ("other") |

Task metrics (``metrics.py``) go to the Summary panel; their rows with ``t_start`` / ``label`` to Events.
"""

from __future__ import annotations

import json
import math

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from . import log
from .metrics import markdown, timeline_marks
from .robot import RobotModel
from .run import Run, column, columns

AXES = "xyz"
SKIP = {"ts", "t_s", "t", "state_stamp", "block_stamp", "stamp", "seq", "block_seq"}
MAX_COLUMNS = 48  # per "other" tab
POSES = {"ee_pose": log.ROBOT, "target_pose": log.TARGET}
FORCE_SCALE = 0.01  # [m/N] of the force arrows


class Layout:
    """Logs a run into the active recording and collects the plot tabs for the blueprint."""

    def __init__(self, run: Run, sim: Run | None = None, dry: bool = False):
        self.run, self.sim, self.dry = run, sim, dry
        self.tabs: list[rrb.Container] = []
        self.has_3d = False
        self.used: dict[str, set[str]] = {"action": set(), "obs": set()}
        t = run.times("obs")
        self.span = (float(t[0]), float(t[-1])) if t is not None and len(t) else None

    # -- helpers ----------------------------------------------------------------------------------

    def _cols(self, stream: str, prefix: str, n: int):
        v = columns(self.run.stream(stream), prefix, n)
        if v is not None:
            self.used.setdefault(stream, set()).update(f"{prefix}_{i}" for i in range(n))
        return v

    def _col(self, stream: str, name: str):
        v = column(self.run.stream(stream), name)
        if v is not None:
            self.used.setdefault(stream, set()).add(name)
        return v if v is not None and np.isfinite(v).any() else None

    def _crop(self, t: np.ndarray, margin: float = 1.0) -> np.ndarray:
        """Samples within the episode +- `margin` (moves before it would set the plots' scale)."""
        if self.span is None:
            return np.ones(len(t), bool)
        return (t >= self.span[0] - margin) & (t <= self.span[1] + margin)

    @staticmethod
    def _ts(name, origin, **kw):
        return rrb.TimeSeriesView(name=name, origin=origin, **kw)

    # -- parts ------------------------------------------------------------------------------------

    def robot(self) -> None:
        joints = self.run.joint_positions()
        if joints is None:
            return
        self.used["obs"].update(f"joint_q_{i}" for i in range(7))
        self.has_3d = True
        if self.dry:
            return
        model = RobotModel()
        model.log_static()
        model.log_trajectory(*joints)
        self.has_3d = True

    def tracking(self) -> None:
        run, sim = self.run, self.sim
        t = run.times("obs")
        target, tip = self._cols("action", "target", 3), self._cols("obs", "fingertip", 3)
        if tip is None:
            return
        self.has_3d = True
        start = self.start
        name = "robot" if run.is_robot else "run"
        log.moving_point("world/fingertip", t, tip, log.ROBOT, 0.012)
        log.path("world/paths/fingertip", tip, log.ROBOT)
        if target is not None:
            n = min(len(target), len(tip))
            ta = run.times("action")
            log.moving_point("world/target", ta, target, log.TARGET, 0.004)
            log.path("world/paths/target", target, log.TARGET)
            err = (tip[:n] - target[:n]) * 1e3
        sim_tip = columns(sim.stream("obs"), "fingertip", 3) if sim is not None else None
        sim_start = sim_target = None
        if sim_tip is not None:
            sim_start = self.sim_start
            ts = sim.times("obs")
            log.moving_point("world/sim/fingertip", ts, sim_tip - sim_start + start, log.SIM, 0.006)
            log.path("world/paths/sim_fingertip", sim_tip - sim_start + start, log.SIM)
            sim_target = columns(sim.stream("action"), "target", 3)
        for k, ax in enumerate(AXES):
            if target is not None:
                log.series(f"plots/position/{ax}/target", run.times("action"), (target[:, k] - start[k]) * 1e3, "target", log.TARGET)
                log.series(f"plots/error/{ax}/run", t[:n], err[:, k], name, log.ROBOT)
            log.series(f"plots/position/{ax}/run", t, (tip[:, k] - start[k]) * 1e3, name, log.ROBOT)
            if sim_tip is not None:
                log.series(f"plots/position/{ax}/sim", sim.times("obs"), (sim_tip[:, k] - sim_start[k]) * 1e3, "sim", log.SIM)
                if sim_target is not None:
                    m = min(len(sim_tip), len(sim_target))
                    log.series(f"plots/error/{ax}/sim", sim.times("obs")[:m], (sim_tip[:m, k] - sim_target[:m, k]) * 1e3, "sim", log.SIM)
        views = [self._ts(f"position {ax} [mm] (from the start)", f"plots/position/{ax}") for ax in AXES]
        self.tabs.append(rrb.Vertical(*views, name="Position"))
        if target is not None:
            log.series("plots/error/norm/run", t[:n], np.linalg.norm(err, axis=1), name, log.ROBOT)
            if sim_tip is not None and sim_target is not None:
                m = min(len(sim_tip), len(sim_target))
                log.series("plots/error/norm/sim", sim.times("obs")[:m], np.linalg.norm(sim_tip[:m] - sim_target[:m], axis=1) * 1e3, "sim", log.SIM)
            views = [self._ts(f"error {ax} [mm]", f"plots/error/{ax}") for ax in AXES] + [self._ts("error norm [mm]", "plots/error/norm")]
            self.tabs.append(rrb.Vertical(*views, name="Tracking error"))

    def force(self) -> None:
        run = self.run
        t, ta = run.times("obs"), run.times("action")
        views = []
        fn, w, cmd = self._col("obs", "force_norm"), self._cols("obs", "flange_wrench", 6), self._cols("action", "force", 3)
        if fn is not None or w is not None or cmd is not None:
            if fn is not None:
                log.series("plots/force/f/norm", t, fn, "|F| on the hand", log.NEUTRAL)
            if w is not None:
                for k, ax in enumerate(AXES):
                    log.series(f"plots/force/f/flange_{ax}", t, w[:, k], f"F{ax} (flange)", log.AXIS[ax], 1.0)
                    log.series(f"plots/force/torque/flange_{ax}", t, w[:, 3 + k], f"M{ax} (flange)", log.AXIS[ax], 1.0)
            if cmd is not None:
                for k, ax in enumerate(AXES):
                    log.series(f"plots/force/commanded/{ax}", ta, cmd[:, k], f"F{ax} commanded (base)", log.AXIS[ax], 2.0)
                tip = columns(run.stream("obs"), "fingertip", 3)
                if tip is not None:
                    n = min(len(tip), len(cmd))
                    _arrows("world/force_commanded", ta[:n], tip[:n], cmd[:n] * FORCE_SCALE, (230, 140, 20))
            views.append(self._ts("measured force [N]", "plots/force/f"))
            if w is not None:
                views.append(self._ts("measured moment [N m]", "plots/force/torque"))
            if cmd is not None:
                views.append(self._ts("commanded feedforward force [N]", "plots/force/commanded"))
            self.tabs.append(rrb.Vertical(*views, name="Force"))

    def block(self) -> None:
        run = self.run
        t = run.times("obs")
        pos, quat = self._cols("obs", "block_pos", 3), self._cols("obs", "block_quat", 4)
        cam = run.stream("camera")
        if pos is None and cam is None and self._col("obs", "tilt") is None:
            return
        views = []
        if pos is not None:
            ok = np.all(np.isfinite(pos), axis=1)
            if quat is not None:
                ok &= np.all(np.isfinite(quat), axis=1)
            if ok.any():
                self.has_3d = True
                size = run.metadata.get("block_size_dwh") or _json(run.path / "meta.json").get("block_size_dwh")
                half = 0.5 * np.asarray(size, dtype=float) if size is not None else np.full(3, 0.01)
                rr.log("world/block/box", rr.Boxes3D(half_sizes=[half], colors=[(170, 120, 60)], fill_mode="solid" if size is not None else "line"), static=True)
                rr.send_columns(
                    "world/block",
                    indexes=[rr.TimeColumn("time", duration=t[ok])],
                    columns=rr.Transform3D.columns(translation=pos[ok], quaternion=quat[ok] if quat is not None else np.tile([0, 0, 0, 1.0], (int(ok.sum()), 1))),
                )
            for k, ax in enumerate(AXES):
                log.series(f"plots/block/pos/{ax}", t, pos[:, k] * 1e3, f"{ax} (held)", log.AXIS[ax], 1.5)
            views.append(self._ts("block position [mm] (base)", "plots/block/pos"))
        if cam is not None:
            tc = run.times("camera")
            p = columns(cam, "block_pos", 3)
            if p is not None:
                for k, ax in enumerate(AXES):
                    log.series(f"plots/block/pos/{ax}_camera", tc, p[:, k] * 1e3, f"{ax} (camera frames)", log.AXIS[ax], 0.8)
                if pos is None:
                    views.append(self._ts("block position [mm] (camera)", "plots/block/pos"))
            for key, name in (("latency", "camera latency [ms]"), ("detect_time", "detection time [ms]")):
                v = column(cam, key)
                if v is not None:
                    log.series(f"plots/block/camera/{key}", tc, v * 1e3, name)
            views.append(self._ts("camera [ms]", "plots/block/camera"))
        tilt, slip = self._col("obs", "tilt"), self._col("obs", "slip")
        if tilt is not None:
            log.series("plots/block/tilt/run", t, np.degrees(tilt), "tilt", log.ROBOT)
            sim_tilt = column(self.sim.stream("obs"), "tilt") if self.sim is not None else None
            if sim_tilt is not None:
                log.series("plots/block/tilt/sim", self.sim.times("obs"), np.degrees(sim_tilt), "sim", log.SIM)
            views.append(self._ts("tilt [deg]", "plots/block/tilt"))
        if slip is not None:
            log.series("plots/block/slip", t, slip * 1e3, "slip [mm]", log.NEUTRAL)
            views.append(self._ts("slip [mm]", "plots/block/slip"))
        status = False
        for key, name, scale in (
            ("block_visible", "visible", 1.0),
            ("block_n_tags", "tags seen", 1.0),
            ("block_error_px", "reprojection error [px]", 1.0),
            ("block_age", "age [ms]", 1e3),
            ("block_latency", "latency [ms]", 1e3),
        ):
            v = self._col("obs", key)
            if v is not None:
                log.series(f"plots/block/status/{key}", t, v * scale, name)
                status = True
        if status:
            views.append(self._ts("detection status", "plots/block/status"))
        if views:
            self.tabs.append(rrb.Vertical(*views, name="Block"))

    def timing(self) -> None:
        run = self.run
        t = run.times("obs")
        if run.stream("obs") is None or t is None:
            return
        views = []
        if len(t) > 1:
            log.series("plots/timing/ms/period", t[1:], np.diff(t) * 1e3, "step period", log.NEUTRAL)
        for key, name, color in (("lateness", "loop lateness", (230, 75, 60)), ("state_age", "state age", (60, 120, 230))):
            v = self._col("obs", key)
            if v is not None:
                log.series(f"plots/timing/ms/{key}", t, v * 1e3, name, color)
        views.append(self._ts("timing [ms]", "plots/timing/ms"))
        cs = self._col("obs", "command_success_rate")
        if cs is not None:
            log.series("plots/timing/command_success_rate", t, cs, "command success rate (libfranka)", log.NEUTRAL)
            views.append(self._ts("command success rate", "plots/timing/command_success_rate"))
        self.tabs.append(rrb.Vertical(*views, row_shares=[3] + [1] * (len(views) - 1), name="Timing"))

    def joints(self) -> None:
        run = self.run
        rs = run.stream("robot_state")
        groups = []
        if rs is not None:
            tr = run.times("robot_state")
            keep = self._crop(tr)
            rs, tr = rs[keep], tr[keep]
            for key, group, title in (
                ("measured_joint_state.position", "q", "q [rad]"),
                ("measured_joint_state.velocity", "dq", "dq [rad/s]"),
                ("desired_joint_state.effort", "tau_cmd", "commanded torque [N m]"),
                ("measured_joint_state.effort", "tau_measured", "measured torque [N m]"),
            ):
                found = False
                for i in range(7):
                    v = column(rs, f"{key}_{i}")
                    if v is not None:
                        log.series(f"plots/joints/{group}/j{i + 1}", tr, v, f"j{i + 1}", log.JOINTS[i], 1.0)
                        found = True
                if found:
                    groups.append(self._ts(title, f"plots/joints/{group}"))
        else:
            t = run.times("obs")
            for prefix, group, title in (("joint_q", "q", "q [rad]"), ("joint_qd", "dq", "dq [rad/s]")):
                v = self._cols("obs", prefix, 7)
                if v is not None:
                    for i in range(7):
                        log.series(f"plots/joints/{group}/j{i + 1}", t, v[:, i], f"j{i + 1}", log.JOINTS[i], 1.0)
                    groups.append(self._ts(title, f"plots/joints/{group}"))
        if groups:
            self.tabs.append(rrb.Vertical(*groups, name="Joints"))

    def poses(self) -> None:
        for name, color in POSES.items():
            df = self.run.stream(name)
            if df is not None and "pose.position.x" in df:
                p = df[["pose.position.x", "pose.position.y", "pose.position.z"]].to_numpy(dtype=float)
                t = self.run.times(name)
                from .robot import _decimate

                keep = _decimate(t, 100.0)
                log.moving_point(f"world/{name}", t[keep], p[keep], color, 0.008 if name == "ee_pose" else 0.005)
                log.path(f"world/paths/{name}", p[keep], color)
                self.has_3d = True

    def other(self) -> None:
        """Every numeric column not shown yet: a tab per stream."""
        run = self.run
        for name, df in run.streams.items():
            if name in ("event", "robot_state", "camera", "metrics") or not len(df):
                continue
            t = run.times(name)
            cols = []
            for col in df.columns:
                if col in SKIP or col in self.used.get(name, set()):
                    continue
                v = column(df, col)
                if v is None or not np.isfinite(v).any() or np.nanmax(v) == np.nanmin(v):
                    continue
                cols.append((col, v))
            for col, v in cols[:MAX_COLUMNS]:
                log.series(f"plots/other/{name}/{col}", t, v, col, None, 1.0)
            if cols:
                self.tabs.append(rrb.TimeSeriesView(name=f"{name} (other)" if name in ("action", "obs") else name, origin=f"plots/other/{name}"))

    def events(self, metrics: dict) -> None:
        for t, text in timeline_marks(metrics):
            log.event("events", t, text)
        for t, label, details in self.run.events():
            log.event("events", t, f"{label}{': ' + details if details else ''}", "WARN" if label == "abort" else "INFO")

    # -- all --------------------------------------------------------------------------------------

    def log_all(self, metrics: dict, sim_metrics: dict | None = None) -> None:
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        self.start = _start(self.run, metrics)
        self.sim_start = _start(self.sim, sim_metrics or {}) if self.sim is not None else None
        if self.start is None:
            self.start = np.zeros(3)
        if self.sim is not None and self.sim_start is None:
            self.sim_start = self.start
        self.robot()
        self.tracking()
        self.force()
        self.block()
        self.timing()
        self.joints()
        self.poses()
        self.other()
        self.events(metrics)
        log.markdown("summary", markdown(self.run, metrics, self.sim, sim_metrics))

    def blueprint(self) -> rrb.Blueprint:
        side = [rrb.TextDocumentView(name="Summary", origin="summary"), rrb.TextLogView(name="Events", origin="events")]
        left = rrb.Vertical(log.view_3d(self.start if self.has_3d else None), rrb.Tabs(*side), row_shares=[3, 2]) if self.has_3d else rrb.Vertical(*side)
        tabs = self.tabs or [rrb.TextDocumentView(name="(no plots)", origin="summary")]
        return rrb.Blueprint(rrb.Horizontal(left, rrb.Tabs(*tabs), column_shares=[2, 3]), log.time_panel(), collapse_panels=True)


def _start(run: Run | None, metrics: dict) -> np.ndarray | None:
    s = (metrics.get("task") or {}).get("start")
    if s is not None and len(s) == 3 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in s):
        return np.asarray(s, dtype=float)
    return run.start() if run is not None else None


def _arrows(entity: str, t: np.ndarray, origins: np.ndarray, vectors: np.ndarray, color) -> None:
    ok = np.all(np.isfinite(origins), axis=1) & np.all(np.isfinite(vectors), axis=1)
    if not ok.any():
        return
    rr.log(entity, rr.Arrows3D.from_fields(colors=[color], radii=[0.002]), static=True)
    ones = np.ones(int(ok.sum()), dtype=int)
    rr.send_columns(
        entity,
        indexes=[rr.TimeColumn("time", duration=t[ok])],
        columns=rr.Arrows3D.columns(origins=origins[ok], vectors=vectors[ok]).partition(ones),
    )


def _json(path) -> dict:
    try:
        return json.loads(path.read_text()) if path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        return {}
