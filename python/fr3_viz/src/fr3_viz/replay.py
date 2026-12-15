"""A run to a Rerun recording (``.rrd``): 3D robot, task-specific plots and metrics, a layout.

    from fr3_viz.replay import convert
    convert("experiments/pivot_sim2real/data/reach_0_...", "reach_0.rrd", sim="~/data/nonprehensile/reach/sim")

Task layouts: ``reach`` (fr3_gym's reach / contact_lab's reach_test). Other runs get the robot in 3D
(if joints were logged), every numeric ``obs`` / ``action`` value as a plot, and the events.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from . import log, reach
from .robot import RobotModel
from .run import Run, column

DEFAULT_SIM = {"reach": Path(os.environ.get("NONPREHENSILE_DATA", "~/data/nonprehensile")).expanduser() / "reach" / "sim"}


def default_sim(run: Run) -> Path | None:
    """The sim run a robot run is compared with by default (reach: contact_lab's ``reach_test.py --record --run sim``)."""
    if not run.is_robot:
        return None
    p = DEFAULT_SIM.get(run.task)
    return p if p is not None and (p / "samples.mcap").is_file() else None


def _log_robot(run: Run) -> None:
    joints = run.joint_positions()
    if joints is None:
        return
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    model = RobotModel()
    model.log_static()
    model.log_trajectory(*joints)


MAX_COLUMNS = 48  # per stream, in the generic layout
POSES = {"ee_pose": log.ROBOT, "target_pose": log.TARGET}


def _plot_columns(df) -> list[str]:
    """Numeric columns that change (constant flags and the ``t_s`` copy of the time are left out)."""
    out = []
    for col in df.columns:
        if col in ("ts", "t_s"):
            continue
        v = column(df, col)
        if v is None or not np.isfinite(v).any() or np.nanmax(v) == np.nanmin(v):
            continue
        out.append(col)
    return out[:MAX_COLUMNS]


def generic_streams(run: Run) -> list[str]:
    return [name for name in run.streams if name not in ("event", "metrics") and run.stream(name) is not None and _plot_columns(run.stream(name))]


def _log_generic(run: Run) -> dict:
    for name in generic_streams(run):
        df, t = run.stream(name), run.times(name)
        for col in _plot_columns(df):
            log.series(f"plots/{name}/{col}", t, column(df, col), col, None, 1.0)
    for name, color in POSES.items():
        df = run.stream(name)
        if df is not None and "pose.position.x" in df:
            p = df[["pose.position.x", "pose.position.y", "pose.position.z"]].to_numpy(dtype=float)
            t = run.times(name)
            keep = _every(t, 0.01)
            log.moving_point(f"world/{name}", t[keep], p[keep], color, 0.008 if name == "ee_pose" else 0.005)
            log.path(f"world/paths/{name}", p[keep], color)
    for t, label, details in run.events():
        log.event("events", t, f"{label}{': ' + details if details else ''}", "WARN" if label == "abort" else "INFO")
    meta = json.dumps(run.metadata, indent=1, default=str)
    outcome = run.outcome()
    log.markdown("summary", f"# {run.name}\n\n{'outcome: **' + outcome + '**' if outcome else ''}\n\n## metadata\n\n```json\n{meta[:6000]}\n```")
    return {"task": run.task, "outcome": outcome}


def _every(t, period: float) -> np.ndarray:
    from .robot import _decimate

    return _decimate(t, 1.0 / period)


def _generic_blueprint(run: Run) -> rrb.Blueprint:
    has_3d = run.joint_positions() is not None or any(run.stream(n) is not None for n in POSES)
    left = [rrb.TextDocumentView(name="Summary", origin="summary"), rrb.TextLogView(name="Events", origin="events")]
    if has_3d:
        left = [log.view_3d(), rrb.Tabs(*left)]
    tabs = [rrb.TimeSeriesView(name=name, origin=f"plots/{name}") for name in generic_streams(run)] or [rrb.TextDocumentView(name="(no plots)", origin="summary")]
    return rrb.Blueprint(
        rrb.Horizontal(rrb.Vertical(*left, row_shares=[3, 2] if has_3d else [1, 1]), rrb.Tabs(*tabs), column_shares=[2, 3]),
        log.time_panel(),
        collapse_panels=True,
    )


def blueprint_for(run: Run, sim: Run | None = None) -> rrb.Blueprint:
    return reach.blueprint(run, sim) if run.task == "reach" else _generic_blueprint(run)


def record(run: Run, sim: Run | None = None) -> dict:
    """Log `run` (and `sim`) into the active recording. Returns the metrics."""
    _log_robot(run)
    if run.task == "reach":
        return reach.log_reach(run, sim)
    return _log_generic(run)


def convert(run_dir, out: str | Path | None = None, sim: str | Path | None | bool = None) -> tuple[Path, dict]:
    """Write `run_dir` as a ``.rrd`` (default ``<run>/.fr3_viz/replay.rrd``). `sim`: a sim run to
    overlay; None picks the default for the task, False none. Returns `(path, metrics)`."""
    run = Run.load(run_dir)
    sim_path = default_sim(run) if sim is None else (Path(sim).expanduser() if sim else None)
    sim_run = Run.load(sim_path) if sim_path is not None else None
    out = Path(out) if out is not None else run.path / ".fr3_viz" / "replay.rrd"
    out.parent.mkdir(parents=True, exist_ok=True)
    # one application per layout: the viewer keeps a layout per application, so a run never opens
    # with another task's layout; the run's layout is also made active (user tweaks last a session)
    stream = rr.RecordingStream(f"fr3_viz {run.task}", recording_id=f"{run.path}")
    stream.save(out)
    stream.send_blueprint(blueprint_for(run, sim_run), make_active=True, make_default=True)
    stream.send_recording_name(run.name)
    with stream:
        metrics = record(run, sim_run)
    stream.flush()
    stream.disconnect()
    if sim_path is not None:
        metrics["sim_run"] = str(sim_path)
    return out, metrics
