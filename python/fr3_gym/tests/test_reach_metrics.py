"""reach_metrics on synthetic streams (dicts of arrays, the layout FR3Env logs)."""

import numpy as np
import pytest
from fr3_gym.tasks import TASK_METRICS, reach_metrics
from fr3_gym.tasks.reach import ReachConfig, programme_target, reach_programme

RATE = 100.0
TAU = 0.05  # first-order lag of the synthetic fingertip [s]
START = np.array([0.45, 0.0, 0.35])


def streams(stuck: float = 0.0, abort_at: float | None = None, reset_event: bool = True) -> dict:
    """The reach programme followed by a first-order lag that stops `stuck` [m] short along the axis
    furthest from its target (friction-like); `abort_at` [s] ends it with an ``abort`` event."""
    segments = reach_programme(ReachConfig())
    total = sum(s.duration for s in segments)
    t0, dt, tip = 2.0, 1.0 / RATE, START.copy()
    ts, targets, phases, tips = [], [], [], []
    for k in range(int(round(total * RATE))):
        t = k * dt
        if abort_at is not None and t >= abort_at:
            break
        target, phase = programme_target(segments, START, t)
        goal = target.copy()
        ax = int(np.argmax(np.abs(target - tip)))
        if abs(target[ax] - tip[ax]) > stuck:
            goal[ax] -= stuck * np.sign(target[ax] - tip[ax])
        tip = tip + (goal - tip) * (1.0 - np.exp(-dt / TAU))
        ts.append(t0 + t)
        targets.append(target)
        phases.append(phase)
        tips.append(tip.copy())
    ts, targets, tips = np.array(ts), np.array(targets), np.array(tips)
    action = {"ts": ts, "phase": np.array(phases, dtype=float), **{f"target_{i}": targets[:, i] for i in range(3)}}
    obs = {"ts": ts + 0.001, **{f"fingertip_{i}": tips[:, i] for i in range(3)}}
    labels, fingertips = [], []
    if reset_event:
        labels.append("reset")
        fingertips.append(START)
    labels.append("abort" if abort_at is not None else "truncated")
    fingertips.append(np.full(3, np.nan))
    fingertips = np.array(fingertips)
    event = {"label": labels, **{f"fingertip_{i}": fingertips[:, i] for i in range(3)}}
    return {"action": action, "obs": obs, "event": event}


def test_registered():
    assert TASK_METRICS["reach"] is reach_metrics


def test_segments():
    m = reach_metrics(streams())
    segs = m["segments"]
    assert [s["kind"] for s in segs] == ["step"] * 6 + ["move"] * 6
    assert segs[0]["label"] == "step +x 10 mm" and segs[7]["label"] == "move -x 100 mm"
    assert segs[0]["t_start"] == pytest.approx(0.0, abs=0.002) and segs[1]["t_start"] == pytest.approx(1.0, abs=0.011)
    np.testing.assert_allclose(m["start"], START)
    assert m["segments_done"] == 12


def test_lag():
    m = reach_metrics(streams())
    for s in m["segments"]:
        if s["kind"] == "step":  # first-order lag: 10-90 % in tau ln 9, sampled at 100 Hz
            assert s["rise_time_ms"] == pytest.approx(TAU * np.log(9) * 1e3, abs=11)
        assert s["overshoot_pct"] == pytest.approx(0.0, abs=1e-6)
        assert s["final_error_mm"] < 0.01
        assert s["cross_axis_peak_mm"] < 1e-6
    assert m["final_error_move_mm"] < 0.01


def test_static_error():
    """A fingertip stopping 2 mm short shows as 2 mm final error, never settled; rise still defined."""
    m = reach_metrics(streams(stuck=0.002))
    for s in m["segments"]:
        assert s["final_error_mm"] == pytest.approx(2.0, abs=0.05), s["label"]
    assert m["final_error_step_mm"] == pytest.approx(2.0, abs=0.05)
    assert all(np.isfinite(s["rise_time_ms"]) for s in m["segments"] if s["kind"] == "step")


def test_abort():
    m = reach_metrics(streams(abort_at=4.5))
    assert m["segments"][-1]["cut"] and m["segments"][-1]["label"].endswith("(cut)")
    assert m["segments_done"] == 4  # aborted in the 5th 1 s step


def test_sim_run_without_reset_event():
    """contact_lab's sim runs have no reset event: the start is the programme's end (it returns there)."""
    m = reach_metrics(streams(reset_event=False))
    np.testing.assert_allclose(m["start"], START, atol=1e-9)
    assert m["segments_done"] == 12


def test_empty():
    assert reach_metrics({}) == {}
