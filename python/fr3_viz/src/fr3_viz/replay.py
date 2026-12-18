"""A run to a Rerun recording (``.rrd``): what the run logged, laid out by ``layout.py``, and its metrics.

from fr3_viz.replay import convert
convert("experiments/pivot_sim2real/data/reach_0_...", "reach_0.rrd", sim="~/data/nonprehensile/reach/sim")
"""

from __future__ import annotations

import os
from pathlib import Path

import rerun as rr

from .layout import Layout
from .metrics import all_metrics
from .run import Run, data_dir, resolve

# sim runs robot runs are compared with by default, per task: contact_lab's runs, relative to
# $NONPREHENSILE_DATA, else the first of $FRANKA_DATA_DIR/nonprehensile and ~/data/nonprehensile found
DEFAULT_SIM = {"reach": Path("reach") / "sim"}


def sim_roots() -> list[Path]:
    if os.environ.get("NONPREHENSILE_DATA"):
        return [Path(os.environ["NONPREHENSILE_DATA"]).expanduser()]
    roots = [Path("~/data/nonprehensile").expanduser()]
    d = data_dir()
    return ([d / "nonprehensile"] if d is not None else []) + roots


def default_sim(run: Run) -> Path | None:
    """The sim run a robot run is compared with by default (reach: contact_lab's ``reach_test.py --record --run sim``)."""
    if not run.is_robot or run.task not in DEFAULT_SIM:
        return None
    for root in sim_roots():
        p = root / DEFAULT_SIM[run.task]
        if (p / "samples.mcap").is_file():
            return p
    return None


def dry_layout(run: Run, sim: Run | None, metrics: dict, sim_metrics: dict | None) -> Layout:
    scratch = rr.RecordingStream("fr3_viz_dry")
    memory = scratch.memory_recording()
    with scratch:
        layout = Layout(run, sim, dry=True)
        layout.log_all(metrics, sim_metrics)
    memory.drain_as_bytes()  # discarded
    return layout


def convert(run_dir, out: str | Path | None = None, sim: str | Path | None | bool = None) -> tuple[Path, dict]:
    """Write `run_dir` as a ``.rrd`` (default ``<run>/.fr3_viz/replay.rrd``). `sim`: a sim run to
    overlay; None picks the default for the task, False none. Returns `(path, metrics)`."""
    run = Run.load(resolve(run_dir))
    sim_path = default_sim(run) if sim is None else (resolve(sim) if sim else None)
    sim_run = Run.load(sim_path) if sim_path is not None else None
    out = Path(out) if out is not None else run.path / ".fr3_viz" / "replay.rrd"
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics = all_metrics(run)
    sim_metrics = all_metrics(sim_run) if sim_run is not None else None
    # The layout depends on what is logged, and the viewer only takes it if it comes before the data:
    # a dry pass (no forward kinematics, into memory, discarded) decides it, then the real one. It is
    # sent as the active layout, so a run never opens with one another run left in the viewer.
    dry = dry_layout(run, sim_run, metrics, sim_metrics)
    stream = rr.RecordingStream("fr3_viz", recording_id=f"{run.path}")
    stream.save(out)
    stream.send_blueprint(dry.blueprint(), make_active=True, make_default=True)
    stream.send_recording_name(run.name)
    with stream:
        Layout(run, sim_run).log_all(metrics, sim_metrics)
    stream.flush()
    stream.disconnect()
    if sim_path is not None:
        metrics["sim_run"] = str(sim_path)
    return out, metrics
