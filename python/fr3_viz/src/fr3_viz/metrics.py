"""A run's metrics: generic ones from the stream conventions, the task's own, the run's summary file.

- **generic** (any fr3_gym or contact_lab run): duration, steps, fingertip − target error, force,
  loop timing; from the ``action`` / ``obs`` column names.
- **task**: ``fr3_gym.tasks.TASK_METRICS[run.task](streams, metadata)``, defined next to the task.
  Scalars, plus tables (lists of dicts); table rows with ``t_start`` and ``label`` mark the timeline.
- **summary**: the ``summary.json`` a runner wrote into the run directory (e.g. adl-python's
  ``run_fr3.py``), shown as it is.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from .run import Run, column, columns


def generic_metrics(run: Run) -> dict[str, float]:
    out: dict[str, float] = {}
    t = run.times("obs") if run.stream("obs") is not None else run.times("action")
    if t is not None and len(t) > 1:
        out["steps"] = float(len(t))
        out["duration_s"] = float(t[-1] - t[0])
        dt = np.diff(t) * 1e3
        out["period_mean_ms"], out["period_max_ms"] = float(np.mean(dt)), float(np.max(dt))
    elif run.streams:
        spans = [(float(df["ts"].iloc[0]), float(df["ts"].iloc[-1])) for df in run.streams.values() if len(df)]
        out["duration_s"] = max(b for _, b in spans) - min(a for a, _ in spans)
    err = tracking_error(run)
    if err is not None:
        e = np.linalg.norm(err[1], axis=1) * 1e3
        e = e[np.isfinite(e)]
        if len(e):
            out["tip_error_rms_mm"], out["tip_error_max_mm"] = float(np.sqrt(np.mean(e**2))), float(np.max(e))
    obs = run.stream("obs")
    for key, name, scale, fn in (
        ("lateness", "lateness_p99_ms", 1e3, lambda v: np.percentile(v, 99)),
        ("lateness", "lateness_max_ms", 1e3, np.max),
        ("state_age", "state_age_p99_ms", 1e3, lambda v: np.percentile(v, 99)),
        ("force_norm", "force_max_n", 1.0, np.max),
        ("command_success_rate", "command_success_min", 1.0, np.min),
        ("tilt", "tilt_max_deg", 180.0 / math.pi, np.max),
        ("block_visible", "block_visible_frac", 1.0, np.mean),
    ):
        v = column(obs, key)
        if v is not None and np.isfinite(v).any():
            out[name] = float(fn(v[np.isfinite(v)]) * scale)
    return out


def tracking_error(run: Run) -> tuple[np.ndarray, np.ndarray] | None:
    """`(t, fingertip − target)` paired per step (``action.target`` then the ``obs.fingertip`` after it)."""
    target, tip = columns(run.stream("action"), "target", 3), columns(run.stream("obs"), "fingertip", 3)
    if target is None or tip is None:
        return None
    n = min(len(target), len(tip))
    return run.times("obs")[:n], tip[:n] - target[:n]


def task_metrics(run: Run) -> dict[str, Any]:
    """The task's metrics from fr3_gym (empty if the task has none, or fr3_gym is not installed)."""
    try:
        from fr3_gym.tasks import TASK_METRICS
    except ImportError:
        return {}
    fn = TASK_METRICS.get(run.task)
    return dict(fn(run.streams, run.metadata)) if fn is not None else {}


def summary_file(run: Run) -> dict[str, Any]:
    f = run.path / "summary.json"
    try:
        return json.loads(f.read_text()) if f.is_file() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def all_metrics(run: Run) -> dict[str, Any]:
    """``{"outcome", "generic": {...}, "task": {...}, "summary": {...}}``."""
    return {"outcome": run.outcome(), "generic": generic_metrics(run), "task": task_metrics(run), "summary": summary_file(run)}


def scalars(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if isinstance(v, (int, float, str, bool)) or v is None}


def tables(d: dict[str, Any]) -> dict[str, list[dict]]:
    return {k: v for k, v in d.items() if isinstance(v, list) and v and all(isinstance(r, dict) for r in v)}


def timeline_marks(m: dict[str, Any]) -> list[tuple[float, str]]:
    """`(t, text)` of the task tables' rows that have ``t_start`` and ``label``."""
    out = []
    for name, rows in tables(m.get("task", {})).items():
        for r in rows:
            if "t_start" in r and "label" in r:
                prefix = f"{name[:-1] if name.endswith('s') else name} {r.get('segment', '')}".strip()
                out.append((float(r["t_start"]), f"{prefix}: {r['label']}"))
    return out


# -- markdown -------------------------------------------------------------------------------------

UNITS = {"_mm": " [mm]", "_ms": " [ms]", "_s": " [s]", "_n": " [N]", "_pct": " [%]", "_deg": " [deg]", "_frac": ""}


def label(key: str) -> str:
    for suffix, unit in UNITS.items():
        if key.endswith(suffix):
            return key[: -len(suffix)].replace("_", " ") + unit
    return key.replace("_", " ")


def fmt(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else ""
    if isinstance(v, float):
        if not math.isfinite(v):
            return "–"
        if abs(v) < 1e-3:
            return "0"
        return f"{v:.0f}" if abs(v) >= 100 else f"{v:.3g}" if abs(v) < 1 else f"{v:.1f}"
    return str(v)


def _scalar_table(cols: dict[str, dict[str, Any]]) -> list[str]:
    keys = list(dict.fromkeys(k for d in cols.values() for k in scalars(d)))
    if not keys:
        return []
    names = list(cols)
    lines = ["| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for k in keys:
        lines.append(f"| {label(k)} | " + " | ".join(fmt(cols[n].get(k)) for n in names) + " |")
    return lines


def _row_table(rows: list[dict], skip=("t_start", "cut", "kind")) -> list[str]:
    keys = [k for k in dict.fromkeys(k for r in rows for k in r) if k not in skip]
    lines = ["| " + " | ".join(label(k) for k in keys) + " |", "|---" * len(keys) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(k)) for k in keys) + " |")
    return lines


def markdown(run: Run, m: dict[str, Any], sim: Run | None = None, sim_m: dict[str, Any] | None = None) -> str:
    kind = "robot" if run.is_robot else "sim" if run.task != "generic" else ""
    head = " · ".join(x for x in (f"**{kind} run**" if kind else "", run.task, f"outcome: **{m['outcome']}**" if m.get("outcome") else "") if x)
    lines = [f"# {run.name}", "", head]
    if run.metadata.get("notes"):
        lines += ["", f"_{run.metadata['notes']}_"]
    if sim is not None:
        lines += ["", f"sim overlay: `{sim.path}`"]
    for section, title in (("generic", "Run"), ("task", f"Task ({run.task})")):
        cols = {"this run": m.get(section, {})}
        if sim_m is not None:
            cols["sim"] = sim_m.get(section, {})
        table = _scalar_table(cols)
        if table:
            lines += ["", f"## {title}", "", *table]
    for name, rows in tables(m.get("task", {})).items():
        lines += ["", f"## {name.capitalize()}", "", *_row_table(rows)]
    if m.get("summary"):
        lines += ["", "## summary.json", "", *_scalar_table({"value": m["summary"]})]
        for name, rows in tables(m["summary"]).items():
            lines += ["", f"### {name}", "", *_row_table(rows)]
    return "\n".join(lines)
