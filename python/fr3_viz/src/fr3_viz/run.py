"""A run directory (``experiment_logger``: ``samples.mcap`` + ``metadata.json``) loaded for viewing.

Robot runs (``Robot.record``, ``fr3_gym``) and contact_lab's sim runs share the stream layout the
viewer keys on (see ``layout.py``): ``action`` (``target_*``, ``force_*``, ...), ``obs``
(``fingertip_*``, ``joint_q_*``, ``block_*``, ...), ``event`` (``label``). Robot runs add
``robot_state`` (``FrankaRobotState`` at the recording rate), ``camera`` (detections), ... Times are
the recording's ``ts`` [s]; the viewer's time 0 is the first ``action`` sample (the episode start),
so a robot run and its sim line up.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ENV = "FRANKA_DATA_DIR"


def data_dir() -> Path | None:
    """``$FRANKA_DATA_DIR``: each user's data folder (runs are searched there, relative paths resolved there)."""
    value = os.environ.get(DATA_ENV, "").strip()
    return Path(value).expanduser().resolve() if value else None


def resolve(path) -> Path:
    """`path` as given if it exists (or is absolute), else relative to ``$FRANKA_DATA_DIR`` if found there."""
    p = Path(path).expanduser()
    if p.exists() or p.is_absolute():
        return p
    d = data_dir()
    if d is not None and (d / p).exists():
        return d / p
    return p


def is_run_dir(path: Path) -> bool:
    return (path / "samples.mcap").is_file()


def find_runs(roots, max_depth: int = 4) -> list[Path]:
    """Run directories under `roots` (a run inside a run is not searched)."""
    found = []

    def walk(p: Path, depth: int):
        if is_run_dir(p):
            found.append(p)
            return
        if depth >= max_depth:
            return
        try:
            children = sorted(c for c in p.iterdir() if c.is_dir() and not c.name.startswith("."))
        except OSError:
            return
        for c in children:
            walk(c, depth + 1)

    for root in roots:
        walk(Path(root).expanduser().resolve(), 0)
    return found


def columns(df: pd.DataFrame | None, prefix: str, n: int | None = None) -> np.ndarray | None:
    """`(samples, n)` of the columns ``prefix_0 .. prefix_{n-1}`` (all of them if `n` is None), or None."""
    if df is None:
        return None
    names = []
    i = 0
    while f"{prefix}_{i}" in df.columns and (n is None or i < n):
        names.append(f"{prefix}_{i}")
        i += 1
    if not names or (n is not None and len(names) < n):
        return None
    return df[names].to_numpy(dtype=float)


def column(df: pd.DataFrame | None, name: str) -> np.ndarray | None:
    if df is None or name not in df.columns:
        return None
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)


@dataclass
class Run:
    path: Path
    metadata: dict
    streams: dict[str, pd.DataFrame]
    t0: float = 0.0
    name: str = ""
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path) -> Run:
        from experiment_logger import load_streams

        path = Path(path).expanduser().resolve()
        if not is_run_dir(path):
            raise FileNotFoundError(f"{path} is not a run directory (no samples.mcap)")
        meta_file = path / "metadata.json"
        metadata = json.loads(meta_file.read_text()) if meta_file.is_file() else {}
        streams = {k: v.sort_values("ts").reset_index(drop=True) for k, v in load_streams(path).items() if "ts" in v}
        action = streams.get("action")
        if action is not None and len(action):
            t0 = float(action["ts"].iloc[0])
        else:
            t0 = min((float(v["ts"].iloc[0]) for v in streams.values() if len(v)), default=0.0)
        return cls(path=path, metadata=metadata, streams=streams, t0=t0, name=metadata.get("name") or path.name)

    def stream(self, name: str) -> pd.DataFrame | None:
        df = self.streams.get(name)
        return df if df is not None and len(df) else None

    def times(self, name: str) -> np.ndarray | None:
        df = self.stream(name)
        return None if df is None else df["ts"].to_numpy(dtype=float) - self.t0

    @property
    def task(self) -> str:
        """The run's ``metadata["task"]``; for runs that don't record it: ``pivot`` (adl-python's
        ``run_fr3.py``), ``reach`` (contact_lab's ``reach_test.py``), else ``generic``."""
        meta = self.metadata
        if meta.get("task"):
            return str(meta["task"])
        if "reach_config" in meta:
            return "reach"
        if meta.get("runner") == "run_fr3.py":
            return "pivot"
        cfg = meta.get("config", {})
        if isinstance(cfg, dict) and {"step_size", "move_size"} <= set(cfg):
            return "reach"
        return "generic"

    @property
    def is_robot(self) -> bool:
        return self.stream("robot_state") is not None or "robot" in self.metadata

    def joint_positions(self) -> tuple[np.ndarray, np.ndarray] | None:
        """`(t, q (n, 7))` for the 3D robot: the robot state (all the recording), else the obs."""
        rs = self.stream("robot_state")
        if rs is not None:
            q = np.stack([column(rs, f"measured_joint_state.position_{i}") for i in range(7)], axis=1) if "measured_joint_state.position_0" in rs else None
            if q is not None:
                return self.times("robot_state"), q
        for name, prefix in (("obs", "joint_q"), ("joint_states", "position")):
            q = columns(self.stream(name), prefix, 7)
            if q is not None:
                return self.times(name), q
        return None

    def events(self) -> list[tuple[float, str, str]]:
        """`(t, label, details)` from the ``event`` stream."""
        ev = self.stream("event")
        if ev is None:
            return []
        out = []
        for _, row in ev.iterrows():
            label = str(row["label"]) if "label" in ev.columns and pd.notna(row["label"]) else "event"
            details = ", ".join(f"{k}={row[k]}" for k in ev.columns if k not in ("ts", "label") and pd.notna(row[k]) and not str(k).startswith("fingertip"))
            out.append((float(row["ts"]) - self.t0, label, details))
        return out

    def start(self) -> np.ndarray | None:
        """The fingertip where the episode started: at the ``reset`` event, else the first sample."""
        ev = self.stream("event")
        p = columns(ev, "fingertip", 3)
        if p is not None and "label" in ev.columns:
            for label, row in zip(ev["label"], p):
                if label == "reset" and np.all(np.isfinite(row)):
                    return row
        tip = columns(self.stream("obs"), "fingertip", 3)
        return tip[0] if tip is not None and len(tip) else None

    def outcome(self) -> str:
        """How the episode ended: the runner's ``summary.json`` ``result`` if any, else the last event
        that is not ``reset`` (``truncated``, ``abort: ...``)."""
        summary = self.path / "summary.json"
        if summary.is_file():
            try:
                result = json.loads(summary.read_text()).get("result")
                if result:
                    return str(result)
            except (OSError, json.JSONDecodeError, AttributeError):
                pass
        for _, label, details in reversed(self.events()):
            if label == "abort":
                return f"abort: {details.replace('reason=', '').split(', t=')[0]}"
            if label not in ("reset", "tare", "event"):
                return label
        return "" if self.stream("action") is None else "completed"
