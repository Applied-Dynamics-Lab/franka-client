"""Metrics of a reach run (``ReachTask``, or contact_lab's sim reach): per segment of the programme.

Every task's metrics have the signature ``metrics(streams, metadata) -> dict`` (``TASK_METRICS`` in
``fr3_gym.tasks``). `streams` maps a stream name to its columns: the pandas frames of
``experiment_logger.load_streams(run_dir)``, or dicts of arrays. The result is flat scalars, plus
lists of dicts (tables), and optionally ``start`` (3 floats: the fingertip where the episode started,
to align runs). Rows with ``t_start`` [s, from the first ``action`` sample] and ``label``
mark the timeline in the viewer (fr3_viz). Plain numpy, so the env never needs a viewer.

The segments are read back from the logged targets and ``phase``, so robot and sim runs are handled
alike, whatever the programme's settings. Error = fingertip − target at the same step. Per segment
[mm, ms, %]:

- ``rise_time``: steps only, 10 → 90 % of the distance the fingertip ends up moving along the step's
  axis (friction can stop it short of the target);
- ``overshoot``: beyond the segment's end target along its axis, % of the segment;
- ``settle_time``: until the fingertip stays within 2 mm of the end target (NaN: never);
- ``final_error``: distance to the end target over the segment's last 0.1 s (what friction leaves);
- ``tracking_rms``, ``max_error``: error norm over the segment;
- ``cross_axis_peak``: largest error perpendicular to the segment's axis.

A segment ended by an abort is marked ``cut`` and left out of the run's averages.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

SETTLE_BAND = 0.002
FINAL_WINDOW = 0.1
AXES = "xyz"


@dataclass
class SegmentSpan:
    """One programme segment as found in a run."""

    index: int
    kind: str  # "step" | "move"
    axis: int
    offset: NDArray  # (3,) [m]
    start: NDArray  # (3,) target before the segment [m]
    i0: int  # first sample
    i1: int  # one past the last sample

    @property
    def label(self) -> str:
        d = self.offset[self.axis]
        return f"{self.kind} {'+' if d >= 0 else '-'}{AXES[self.axis]} {abs(d) * 1e3:.0f} mm"


def _cols(df, prefix: str, n: int) -> NDArray | None:
    names = [f"{prefix}_{i}" for i in range(n)]
    if df is None or not all(name in df for name in names):
        return None
    return np.stack([np.asarray(df[name], dtype=float) for name in names], axis=1)


def _col(df, name: str) -> NDArray | None:
    return None if df is None or name not in df else np.asarray(df[name], dtype=float)


def _labels(events) -> list[str]:
    return [] if events is None or "label" not in events else [str(v) for v in events["label"]]


def find_segments(target: NDArray, phase: NDArray, origin: NDArray) -> list[SegmentSpan]:
    """The segments, one per run of equal ``phase``; a step jumps to its end target at once."""
    segments = []
    start = np.asarray(origin, dtype=float)
    values = phase.astype(int)
    boundaries = np.flatnonzero(np.diff(values)) + 1
    for i0, i1 in zip(np.r_[0, boundaries], np.r_[boundaries, len(values)]):
        end = target[i1 - 1]
        offset = end - start
        axis = int(np.argmax(np.abs(offset)))
        jump = np.linalg.norm(target[i0] - start)
        kind = "step" if np.linalg.norm(offset) > 0 and jump >= 0.9 * np.linalg.norm(offset) else "move"
        segments.append(SegmentSpan(int(values[i0]), kind, axis, offset, start.copy(), int(i0), int(i1)))
        start = end
    return segments


def segment_metrics(t: NDArray, target: NDArray, tip: NDArray, seg: SegmentSpan) -> dict[str, Any]:
    sl = slice(seg.i0, seg.i1)
    t, tip, target = t[sl] - t[seg.i0], tip[sl], target[sl]
    err = np.linalg.norm(tip - target, axis=1)
    end = seg.start + seg.offset
    a = np.zeros(3)
    a[seg.axis] = 1.0
    size = float(seg.offset[seg.axis])
    nan = float("nan")
    out: dict[str, Any] = {"segment": seg.index, "label": seg.label, "kind": seg.kind}
    final = t >= (t[-1] - FINAL_WINDOW)
    # along the axis, from where the fingertip was when the segment started (1 = the whole segment)
    progress = (tip @ a - tip[0] @ a) / size if abs(size) > 1e-6 else np.full(len(t), nan)
    rise = nan
    if seg.kind == "step" and np.isfinite(progress).any():
        reached = float(np.mean(progress[final]))
        if reached > 0.2:
            i10, i90 = np.flatnonzero(progress >= 0.1 * reached), np.flatnonzero(progress >= 0.9 * reached)
            if len(i10) and len(i90):
                rise = float(t[i90[0]] - t[i10[0]]) * 1e3
    out["rise_time_ms"] = rise
    beyond = (tip @ a - end @ a) / size if abs(size) > 1e-6 else np.full(len(t), nan)
    out["overshoot_pct"] = float(max(0.0, np.nanmax(beyond)) * 100.0) if np.isfinite(beyond).any() else nan
    dist_end = np.linalg.norm(tip - end, axis=1)
    outside = np.flatnonzero(dist_end > SETTLE_BAND)
    if len(outside) == 0:
        out["settle_time_ms"] = 0.0
    elif outside[-1] == len(t) - 1:
        out["settle_time_ms"] = nan  # never settled
    else:
        out["settle_time_ms"] = float(t[outside[-1] + 1]) * 1e3
    out["final_error_mm"] = float(np.mean(dist_end[final])) * 1e3
    out["tracking_rms_mm"] = float(np.sqrt(np.mean(err**2))) * 1e3
    out["max_error_mm"] = float(np.max(err)) * 1e3
    cross = (tip - target) - np.outer((tip - target) @ a, a)
    out["cross_axis_peak_mm"] = float(np.max(np.linalg.norm(cross, axis=1))) * 1e3
    return out


def _origin(events, target: NDArray, tip: NDArray) -> NDArray:
    """The target before the first segment: the fingertip at reset (robot runs), else the last
    target if the programme returned there (it ends where it started), else the first fingertip."""
    p = _cols(events, "fingertip", 3)
    labels = _labels(events)
    if p is not None:
        for label, row in zip(labels, p):
            if label == "reset" and np.all(np.isfinite(row)):
                return row
    if np.linalg.norm(target[-1] - tip[0]) < 0.005:
        return target[-1].copy()
    return tip[0].copy()


def _nanmax(v) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.nanmax(v)) if np.isfinite(v).any() else float("nan")


def _nanmean(v) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def reach_metrics(streams: Mapping[str, Any], metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Per-segment metrics (``segments`` table) and their averages over the completed segments."""
    action, obs, events = streams.get("action"), streams.get("obs"), streams.get("event")
    target, tip = _cols(action, "target", 3), _cols(obs, "fingertip", 3)
    if target is None or tip is None or len(target) == 0 or len(tip) == 0:
        return {}
    n = min(len(target), len(tip))
    target, tip = target[:n], tip[:n]
    phase = _col(action, "phase")
    phase = np.zeros(n) if phase is None else phase[:n]
    t_action = np.asarray(action["ts"], dtype=float)
    t = np.asarray(obs["ts"], dtype=float)[:n] - t_action[0]
    origin = _origin(events, target, tip)
    # the programme's length when the run records it (ReachTask.describe): the tail after it is not a segment
    count = len((metadata or {}).get("reach", {}).get("segments", [])) or None
    segs = []
    for span in find_segments(target, phase, origin):
        if count is not None and span.index >= count:
            continue
        row = segment_metrics(t, target, tip, span)
        row["t_start"] = float(t[span.i0])
        segs.append(row)
    if segs and "abort" in _labels(events):
        segs[-1]["cut"] = True
        segs[-1]["label"] += " (cut)"
    done = [s for s in segs if not s.get("cut")]
    finals = {k: [s["final_error_mm"] for s in done if s["kind"] == k] for k in ("step", "move")}
    return {
        "start": origin.tolist(),  # where the programme started: aligns runs in the viewer
        "segments_done": len(done),
        "final_error_step_mm": _nanmean(finals["step"]),
        "final_error_move_mm": _nanmean(finals["move"]),
        "rise_time_ms": _nanmean([s["rise_time_ms"] for s in done]),
        "overshoot_max_pct": _nanmax([s["overshoot_pct"] for s in done]),
        "segments": segs,
    }
