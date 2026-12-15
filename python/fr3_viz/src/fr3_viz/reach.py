"""Reach runs (go-to-pose, stage 1): segment metrics and the replay.

The programme (contact_lab's reach, fr3_gym's ``ReachTask``) is a sequence of segments, one per
``phase``: target **steps** (1 cm, at once) and smooth **moves** (10 cm, minimum jerk), each
followed by a dwell. The segments are read back from the logged targets, so robot and sim runs
are handled alike, whatever the programme's settings.

Metrics per segment [mm, ms, %], with the error = fingertip − target at the same step:

- ``rise_time``: steps only, 10 → 90 % of the distance the fingertip ends up moving along the step's axis;
- ``overshoot``: beyond the segment's end target along its axis, % of the segment;
- ``settle_time``: from the segment start until the fingertip stays within 2 mm of the end target;
- ``final_error``: error norm over the segment's last 0.1 s (what friction leaves);
- ``tracking_rms``, ``max_error``: error norm over the segment;
- ``cross_axis_peak``: largest error perpendicular to the segment's axis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rerun.blueprint as rrb

from . import log
from .run import Run, column, columns

SETTLE_BAND = 0.002
FINAL_WINDOW = 0.1
AXES = "xyz"


@dataclass
class Segment:
    index: int
    kind: str  # "step" | "move"
    axis: int
    offset: np.ndarray  # (3,) [m]
    start: np.ndarray  # (3,) target before the segment [m]
    i0: int  # first sample
    i1: int  # one past the last sample

    @property
    def label(self) -> str:
        d = self.offset[self.axis]
        return f"{self.kind} {'+' if d >= 0 else '-'}{AXES[self.axis]} {abs(d) * 1e3:.0f} mm"


@dataclass
class ReachData:
    """Targets and fingertips of one run, paired per step, and its segments."""

    t: np.ndarray  # (n,) [s], the obs times
    target: np.ndarray  # (n, 3) target sent at the step
    tip: np.ndarray  # (n, 3) fingertip measured after it
    phase: np.ndarray  # (n,)
    origin: np.ndarray  # (3,) target before the first segment
    segments: list[Segment]

    @classmethod
    def from_run(cls, run: Run) -> ReachData | None:
        action, obs = run.stream("action"), run.stream("obs")
        target, tip = columns(action, "target", 3), columns(obs, "fingertip", 3)
        if target is None or tip is None:
            return None
        n = min(len(target), len(tip))
        phase = column(action, "phase")
        phase = np.zeros(n) if phase is None else phase[:n]
        t = run.times("obs")[:n]
        origin = _origin(run, target[:n], tip[:n])
        return cls(t, target[:n], tip[:n], phase, origin, find_segments(target[:n], phase, origin))

    @property
    def error(self) -> np.ndarray:
        return self.tip - self.target


def _origin(run: Run, target: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """The target before the first segment: the fingertip at reset (robot runs), else the last
    target if the programme returned there (it ends where it started), else the first fingertip."""
    ev = run.stream("event")
    if ev is not None and "fingertip_0" in ev.columns and "label" in ev.columns:
        reset = ev[ev["label"] == "reset"]
        if len(reset):
            return reset[["fingertip_0", "fingertip_1", "fingertip_2"]].iloc[0].to_numpy(dtype=float)
    if np.linalg.norm(target[-1] - tip[0]) < 0.005:
        return target[-1].copy()
    return tip[0].copy()


def find_segments(target: np.ndarray, phase: np.ndarray, origin: np.ndarray) -> list[Segment]:
    segments = []
    start = origin
    values = phase.astype(int)
    boundaries = np.flatnonzero(np.diff(values)) + 1
    for i0, i1 in zip(np.r_[0, boundaries], np.r_[boundaries, len(values)]):
        end = target[i1 - 1]
        offset = end - start
        axis = int(np.argmax(np.abs(offset)))
        jump = np.linalg.norm(target[i0] - start)
        kind = "step" if np.linalg.norm(offset) > 0 and jump >= 0.9 * np.linalg.norm(offset) else "move"
        segments.append(Segment(int(values[i0]), kind, axis, offset, start.copy(), int(i0), int(i1)))
        start = end
    return segments


def segment_metrics(data: ReachData, seg: Segment) -> dict[str, float]:
    sl = slice(seg.i0, seg.i1)
    t = data.t[sl] - data.t[seg.i0]
    tip, target = data.tip[sl], data.target[sl]
    err = np.linalg.norm(tip - target, axis=1)
    end = seg.start + seg.offset
    a = np.zeros(3)
    a[seg.axis] = 1.0
    size = float(seg.offset[seg.axis])
    out = {"segment": seg.index, "label": seg.label, "kind": seg.kind, "duration_s": float(t[-1]) if len(t) else 0.0}
    # along the axis, from where the fingertip was when the segment started (1 = the whole segment)
    progress = (tip @ a - tip[0] @ a) / size if abs(size) > 1e-6 and len(t) else np.full(len(t), np.nan)
    final = t >= (t[-1] - FINAL_WINDOW) if len(t) else np.zeros(0, bool)
    rise = np.nan
    if seg.kind == "step" and np.isfinite(progress).any() and final.any():
        # 10 -> 90 % of where the fingertip ends up (friction can stop it short of the target)
        reached = float(np.mean(progress[final]))
        if reached > 0.2:
            i10, i90 = np.flatnonzero(progress >= 0.1 * reached), np.flatnonzero(progress >= 0.9 * reached)
            if len(i10) and len(i90):
                rise = float(t[i90[0]] - t[i10[0]]) * 1e3
    out["rise_time_ms"] = rise
    beyond = (tip @ a - end @ a) / size if abs(size) > 1e-6 else np.full(len(t), np.nan)
    out["overshoot_pct"] = float(max(0.0, np.nanmax(beyond)) * 100.0) if np.isfinite(beyond).any() else np.nan
    dist_end = np.linalg.norm(tip - end, axis=1)
    outside = np.flatnonzero(dist_end > SETTLE_BAND)
    if len(outside) == 0:
        settle = 0.0
    elif outside[-1] == len(t) - 1:
        settle = np.nan  # never settled
    else:
        settle = float(t[outside[-1] + 1]) * 1e3
    out["settle_time_ms"] = settle
    out["final_error_mm"] = float(np.mean(dist_end[final])) * 1e3 if final.any() else np.nan
    out["tracking_rms_mm"] = float(np.sqrt(np.mean(err**2))) * 1e3 if len(err) else np.nan
    out["max_error_mm"] = float(np.max(err)) * 1e3 if len(err) else np.nan
    cross = (tip - target) - np.outer((tip - target) @ a, a)
    out["cross_axis_peak_mm"] = float(np.max(np.linalg.norm(cross, axis=1))) * 1e3 if len(cross) else np.nan
    return out


def run_metrics(run: Run, data: ReachData | None = None) -> dict:
    """The run's summary (index page, replay header) and its per-segment table."""
    data = data or ReachData.from_run(run)
    out: dict = {"task": "reach", "outcome": run.outcome()}
    if data is None:
        return out
    segs = [segment_metrics(data, s) for s in data.segments]
    if segs and str(out["outcome"]).startswith("abort"):
        segs[-1]["cut"] = True  # ended by the abort: not in the averages
        segs[-1]["label"] += " (cut)"
    done = [s for s in segs if not s.get("cut")]
    err = np.linalg.norm(data.error, axis=1) * 1e3
    finals = {k: [s["final_error_mm"] for s in done if s["kind"] == k] for k in ("step", "move")}
    out.update(
        steps=len(data.t),
        duration_s=float(data.t[-1] - data.t[0]) if len(data.t) > 1 else 0.0,
        segments_done=len(done),
        tip_error_rms_mm=float(np.sqrt(np.mean(err**2))),
        tip_error_max_mm=float(np.max(err)),
        final_error_step_mm=_nanmean(finals["step"]),
        final_error_move_mm=_nanmean(finals["move"]),
        rise_time_ms=_nanmean([s["rise_time_ms"] for s in done]),
        segments=segs,
    )
    obs = run.stream("obs")
    for key, name, scale, fn in (
        ("lateness", "lateness_p99_ms", 1e3, lambda v: np.percentile(v, 99)),
        ("lateness", "lateness_max_ms", 1e3, np.max),
        ("state_age", "state_age_p99_ms", 1e3, lambda v: np.percentile(v, 99)),
        ("force_norm", "force_max_n", 1.0, np.max),
        ("command_success_rate", "command_success_min", 1.0, np.min),
    ):
        v = column(obs, key)
        if v is not None and np.isfinite(v).any():
            out[name] = float(fn(v[np.isfinite(v)]) * scale)
    if len(data.t) > 1:
        dt = np.diff(data.t) * 1e3
        out["period_mean_ms"], out["period_max_ms"] = float(np.mean(dt)), float(np.max(dt))
    return out


def _nanmean(v) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def _fmt(v, nd=1) -> str:
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def metrics_markdown(run: Run, metrics: dict, sim_metrics: dict | None = None) -> str:
    m = metrics
    lines = [f"# {run.name}", "", f"**{'robot' if run.is_robot else 'sim'} run** · reach · outcome: **{m.get('outcome') or '–'}**"]
    if run.metadata.get("notes"):
        lines.append(f"\n_{run.metadata['notes']}_")
    lines += [
        "",
        "| | this run" + (" | sim |" if sim_metrics else " |"),
        "|---|---" + ("|---|" if sim_metrics else "|"),
    ]
    rows = [
        ("tip error RMS [mm]", "tip_error_rms_mm"),
        ("tip error max [mm]", "tip_error_max_mm"),
        ("final error after steps [mm]", "final_error_step_mm"),
        ("final error after moves [mm]", "final_error_move_mm"),
        ("step rise time 10-90 % [ms]", "rise_time_ms"),
        ("force max [N]", "force_max_n"),
        ("loop lateness p99 / max [ms]", ("lateness_p99_ms", "lateness_max_ms")),
        ("state age p99 [ms]", "state_age_p99_ms"),
        ("period mean / max [ms]", ("period_mean_ms", "period_max_ms")),
        ("command success min", "command_success_min"),
    ]
    for label, key in rows:

        def val(d):
            if d is None:
                return None
            if isinstance(key, tuple):
                return " / ".join(_fmt(d.get(k)) for k in key) if any(k in d for k in key) else "–"
            return _fmt(d.get(key), 3 if key == "command_success_min" else 1)

        lines.append(f"| {label} | {val(m)} |" + (f" {val(sim_metrics)} |" if sim_metrics else ""))
    segs = m.get("segments") or []
    if segs:
        sim_segs = {s["segment"]: s for s in (sim_metrics or {}).get("segments", [])}
        lines += [
            "",
            "## Segments",
            "",
            "| # | segment | rise [ms] | overshoot [%] | settle [ms] | final [mm] | RMS [mm] | cross [mm] |" + (" sim final / RMS [mm] |" if sim_segs else ""),
            "|---|---|---|---|---|---|---|---|" + ("---|" if sim_segs else ""),
        ]
        for s in segs:
            row = (
                f"| {s['segment']} | {s['label']} | {_fmt(s['rise_time_ms'], 0)} | {_fmt(s['overshoot_pct'])} | {_fmt(s['settle_time_ms'], 0)} | "
                f"{_fmt(s['final_error_mm'])} | {_fmt(s['tracking_rms_mm'])} | {_fmt(s['cross_axis_peak_mm'])} |"
            )
            if sim_segs:
                o = sim_segs.get(s["segment"])
                row += f" {_fmt(o['final_error_mm']) if o else '–'} / {_fmt(o['tracking_rms_mm']) if o else '–'} |"
            lines.append(row)
    lines += [
        "",
        "Errors: fingertip − target at each step. Final: last 0.1 s of the segment. Rise: 10-90 % of the distance actually moved. "
        "Settle: until within 2 mm of the end target (– never).",
    ]
    return "\n".join(lines)


# -- replay ---------------------------------------------------------------------------------------


def log_reach(run: Run, sim: Run | None = None) -> dict:
    """Log a reach run (and its sim counterpart, aligned on the programme's start). Returns the metrics."""
    data = ReachData.from_run(run)
    if data is None:
        return {"task": "reach", "outcome": run.outcome()}
    metrics = run_metrics(run, data)
    sim_data = ReachData.from_run(sim) if sim is not None else None
    sim_metrics = run_metrics(sim, sim_data) if sim_data is not None else None

    o = data.origin
    # 3D
    log.moving_point("world/target", data.t, data.target, log.TARGET, 0.004)
    log.moving_point("world/fingertip", data.t, data.tip, log.ROBOT, 0.015)
    log.path("world/paths/target", data.target, log.TARGET)
    log.path("world/paths/fingertip", data.tip, log.ROBOT)
    if sim_data is not None:
        shift = o - sim_data.origin  # the sim programme drawn from the robot's start
        log.moving_point("world/sim/fingertip", sim_data.t, sim_data.tip + shift, log.SIM, 0.006)
        log.path("world/paths/sim_fingertip", sim_data.tip + shift, log.SIM)

    # position and error per axis [mm], relative to the start
    for k, ax in enumerate(AXES):
        log.series(f"plots/position/{ax}/target", data.t, (data.target[:, k] - o[k]) * 1e3, "target", log.TARGET)
        log.series(
            f"plots/position/{ax}/robot" if run.is_robot else f"plots/position/{ax}/run", data.t, (data.tip[:, k] - o[k]) * 1e3, "robot" if run.is_robot else "run", log.ROBOT
        )
        log.series(f"plots/error/{ax}/run", data.t, data.error[:, k] * 1e3, "robot" if run.is_robot else "run", log.ROBOT)
        if sim_data is not None:
            log.series(f"plots/position/{ax}/sim", sim_data.t, (sim_data.tip[:, k] - sim_data.origin[k]) * 1e3, "sim", log.SIM)
            log.series(f"plots/error/{ax}/sim", sim_data.t, sim_data.error[:, k] * 1e3, "sim", log.SIM)
    log.series("plots/error/norm/run", data.t, np.linalg.norm(data.error, axis=1) * 1e3, "robot" if run.is_robot else "run", log.ROBOT)
    if sim_data is not None:
        log.series("plots/error/norm/sim", sim_data.t, np.linalg.norm(sim_data.error, axis=1) * 1e3, "sim", log.SIM)
    log.series("plots/phase", data.t, data.phase, "segment", log.NEUTRAL)

    _log_forces_timing_joints(run)

    # events: segments and the run's own events
    for seg in data.segments:
        log.event("events", float(data.t[seg.i0]), f"segment {seg.index}: {seg.label}")
    for t, label, details in run.events():
        log.event("events", t, f"{label}{': ' + details if details else ''}", "WARN" if label == "abort" else "INFO")

    log.markdown("summary", metrics_markdown(run, metrics, sim_metrics))
    return metrics


def _log_forces_timing_joints(run: Run) -> None:
    obs = run.stream("obs")
    t = run.times("obs")
    if obs is not None:
        fn = column(obs, "force_norm")
        if fn is not None:
            log.series("plots/force/norm", t, fn, "|F| on the hand", log.NEUTRAL)
        w = columns(obs, "flange_wrench", 6)
        if w is not None:
            for k, ax in enumerate(AXES):
                log.series(f"plots/force/flange_{ax}", t, w[:, k], f"F{ax} (flange)", log.AXIS[ax], 1.0)
        if len(t) > 1:
            log.series("plots/timing/period", t[1:], np.diff(t) * 1e3, "step period [ms]", log.NEUTRAL)
        for key, name, color in (("lateness", "loop lateness", (230, 75, 60)), ("state_age", "state age", (60, 120, 230))):
            v = column(obs, key)
            if v is not None:
                log.series(f"plots/timing/{key}", t, v * 1e3, f"{name} [ms]", color)
        cs = column(obs, "command_success_rate")
        if cs is not None:
            log.series("plots/command_success_rate", t, cs, "command success rate (libfranka)", log.NEUTRAL)
    rs = run.stream("robot_state")
    if rs is not None:
        # the episode +- 1 s: the moves before it would set the scale
        tr = run.times("robot_state")
        if t is not None and len(t):
            keep = (tr >= t[0] - 1.0) & (tr <= t[-1] + 1.0)
            rs, tr = rs[keep], tr[keep]
        for i in range(7):
            for key, group in (
                ("measured_joint_state.position", "q"),
                ("measured_joint_state.velocity", "dq"),
                ("desired_joint_state.effort", "tau_cmd"),
                ("measured_joint_state.effort", "tau_measured"),
            ):
                v = column(rs, f"{key}_{i}")
                if v is not None:
                    log.series(f"plots/joints/{group}/j{i + 1}", tr, v, f"j{i + 1}", log.JOINTS[i], 1.0)


def blueprint(run: Run, sim: Run | None) -> rrb.Blueprint:
    def ts(name, origin, **kw):
        return rrb.TimeSeriesView(name=name, origin=origin, **kw)

    has_joints = run.stream("robot_state") is not None
    tip = columns(run.stream("obs"), "fingertip", 3)
    look_at = tip[0] if tip is not None and np.all(np.isfinite(tip[0])) else None
    plots = [
        rrb.Vertical(*(ts(f"position {ax} [mm]", f"plots/position/{ax}") for ax in AXES), name="Position"),
        rrb.Vertical(*(ts(f"error {ax} [mm]", f"plots/error/{ax}") for ax in AXES), ts("error norm [mm]", "plots/error/norm"), name="Tracking error"),
        rrb.Vertical(
            ts("force [N]", "plots/force"),
            ts("timing [ms]", "plots/timing"),
            ts("command success rate", "plots/command_success_rate"),
            ts("segment", "plots/phase"),
            row_shares=[3, 3, 1, 1],
            name="Force & timing",
        ),
    ]
    if has_joints:
        plots.append(
            rrb.Vertical(
                ts("q [rad]", "plots/joints/q"),
                ts("dq [rad/s]", "plots/joints/dq"),
                ts("commanded torque [N m]", "plots/joints/tau_cmd"),
                ts("measured torque [N m]", "plots/joints/tau_measured"),
                name="Joints",
            )
        )
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                log.view_3d(look_at),
                rrb.Tabs(rrb.TextDocumentView(name="Summary", origin="summary"), rrb.TextLogView(name="Events", origin="events")),
                row_shares=[3, 2],
            ),
            rrb.Tabs(*plots),
            column_shares=[2, 3],
        ),
        log.time_panel(),
        collapse_panels=True,
    )
