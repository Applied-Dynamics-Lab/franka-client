"""Analysis of the reach sim2real runs (robot and sim counterparts). No ROS needed.

    pixi run -e humble python experiments/reach_sim2real/analysis.py SESSION.json [...]   # per condition, robot vs sim
    pixi run -e humble python experiments/reach_sim2real/analysis.py RUN_DIR [...]
    pixi run -e humble python experiments/reach_sim2real/analysis.py --timing SESSION.json   # loop stalls vs GC

What each function measures:

- `summarize`: one line per run (outcome, timing, final errors), printed by the experiment scripts.
- `step_fits`: per step, a second-order response with dead time fitted along the step axis, from
  where the fingertip was to the step's target: natural frequency ωₙ, damping ratio ζ, delay, and
  the fraction reached (< 1: stuck short, friction). Design: ωₙ = √k (k 600 → 24.5 rad/s), ζ the
  controller's. Runs logged with contact_lab's `run_episode` pair each action with the state
  after it (10 ms ahead of fr3_gym's convention): their fits read ωₙ ≈ 34, ζ ≈ 1.3 for an ideal
  ζ 1; `reach_counterpart.py` runs use fr3_gym's convention.
- `move_lags`: per move, the time the fingertip trails the target (velocity cross-correlation).
  A second-order loop without velocity feedforward lags by about 2ζ/ωₙ (57 ms at ζ 0.7, 82 ms at 1.0).
- `holds`: per segment, the last part of the hold: fingertip error (3-D), and with ``robot_state``
  the joint torques the controller commands (``tau_J_d``, gravity excluded) and the joint speeds.
  At rest, a torque held with the arm still is friction holding it (a lower bound of the breakaway).
- `hysteresis`: for `approaches` programmes, the same target reached from below and from beyond:
  the gap between the two holds along the axis is the friction deadband.
- `compare`: per segment, the metrics of a robot run and of its sim counterparts
  (``<run>/sim_<variant>/``, adl-python ``reach_counterpart.py``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from experiment_logger import load_streams
from fr3_gym.tasks import reach_metrics
from fr3_gym.tasks.reach_metrics import FINAL_WINDOW, _origin, find_segments

HOLD_WINDOW = 0.3  # [s] end of each hold used for the rest values
FIT_WINDOW = 0.5  # [s] of each step response fitted


# -- loading ----------------------------------------------------------------------------------------


def load(run_dir) -> dict:
    """The arrays of a run on the action clock (one sample per control step)."""
    run_dir = Path(run_dir)
    streams = load_streams(run_dir)
    meta = json.loads((run_dir / "metadata.json").read_text()) if (run_dir / "metadata.json").is_file() else {}
    action, obs = streams["action"].sort_values("ts"), streams["obs"].sort_values("ts")
    n = min(len(action), len(obs))

    def cols(df, name, k):
        names = [f"{name}_{i}" for i in range(k)]
        return df[names].to_numpy(dtype=float)[:n] if all(c in df for c in names) else None

    out = {
        "dir": run_dir,
        "meta": meta,
        "streams": streams,
        "t": action["ts"].to_numpy(dtype=float)[:n],
        "phase": action["phase"].to_numpy(dtype=float)[:n] if "phase" in action else np.zeros(n),
        "target": cols(action, "target", 3),
        "tip": cols(obs, "fingertip", 3),
        "q": cols(obs, "joint_q", 7),
        "qd": cols(obs, "joint_qd", 7),
    }
    rs = streams.get("robot_state")
    if rs is not None and "desired_joint_state.effort_0" in rs:
        rs = rs.sort_values("ts")
        out["rs_t"] = rs["ts"].to_numpy(dtype=float)
        out["tau_d"] = rs[[f"desired_joint_state.effort_{i}" for i in range(7)]].to_numpy(dtype=float)
        out["tau"] = rs[[f"measured_joint_state.effort_{i}" for i in range(7)]].to_numpy(dtype=float)
        out["dq"] = rs[[f"measured_joint_state.velocity_{i}" for i in range(7)]].to_numpy(dtype=float)
    return out


def segments(run: dict):
    events = run["streams"].get("event")
    origin = _origin(events, run["target"], run["tip"])
    count = len(run["meta"].get("reach", {}).get("segments", [])) or None  # the tail is not a segment
    return [s for s in find_segments(run["target"], run["phase"], origin) if count is None or s.index < count]


def sim_runs(run_dir) -> dict[str, Path]:
    """The run's sim counterparts: ``{variant: dir}``."""
    return {p.name[4:]: p for p in sorted(Path(run_dir).glob("sim_*")) if (p / "samples.mcap").is_file()}


def session_runs(session_file) -> list[Path]:
    session_file = Path(session_file)
    return [session_file.parent / name for name in json.loads(session_file.read_text())["runs"]]


# -- per run ----------------------------------------------------------------------------------------


def summarize(run_dir) -> dict:
    """Outcome, timing and tracking of a run, in one dict."""
    run = load(run_dir)
    m = reach_metrics(run["streams"], run["meta"])
    obs = run["streams"]["obs"]
    events = run["streams"].get("event")
    abort = ""
    if events is not None and "reason" in events:
        reasons = events["reason"].dropna()
        abort = str(reasons.iloc[0]) if len(reasons) else ""
    out = {
        "segments_done": m.get("segments_done"),
        "final_step_mm": round(m.get("final_error_step_mm", np.nan), 2),
        "final_move_mm": round(m.get("final_error_move_mm", np.nan), 2),
        "rise_ms": round(m.get("rise_time_ms", np.nan), 0),
        "late_p99_ms": round(1e3 * float(np.percentile(obs["lateness"], 99)), 2) if "lateness" in obs else None,
        "state_age_p99_ms": round(1e3 * float(np.percentile(obs["state_age"], 99)), 2) if "state_age" in obs else None,
    }
    if abort:
        out["abort"] = abort
    return out


def _second_order_step(t, wn, zeta, delay, gain):
    tau = np.clip(t - delay, 0.0, None)
    if zeta < 1.0 - 1e-6:
        wd = wn * np.sqrt(1.0 - zeta**2)
        y = 1.0 - np.exp(-zeta * wn * tau) * (np.cos(wd * tau) + zeta / np.sqrt(1.0 - zeta**2) * np.sin(wd * tau))
    elif zeta > 1.0 + 1e-6:
        r = np.sqrt(zeta**2 - 1.0)
        s1, s2 = -wn * (zeta - r), -wn * (zeta + r)
        y = 1.0 + (s2 * np.exp(s1 * tau) - s1 * np.exp(s2 * tau)) / (s1 - s2)
    else:
        y = 1.0 - np.exp(-wn * tau) * (1.0 + wn * tau)
    return gain * y


def fit_step(t, progress) -> dict:
    """ωₙ, ζ, delay, gain of a normalized step response (0 → 1 = the whole step)."""
    from scipy.optimize import least_squares

    def residual(p):
        return _second_order_step(t, *p) - progress

    fits = []
    for zeta0 in (0.6, 1.0, 1.5):  # a few starts: the fit is not convex in ζ
        try:
            fits.append(least_squares(residual, [25.0, zeta0, 0.005, 1.0], bounds=([3.0, 0.1, 0.0, 0.2], [150.0, 4.0, 0.08, 1.3])))
        except ValueError:
            continue
    if not fits:
        return {}
    best = min(fits, key=lambda f: f.cost)
    wn, zeta, delay, gain = best.x
    rms = float(np.sqrt(np.mean(best.fun**2)))
    return {"wn": float(wn), "zeta": float(zeta), "delay_ms": float(delay * 1e3), "gain": float(gain), "fit_rms": rms}


def step_fits(run: dict) -> list[dict]:
    out = []
    t, tip = run["t"], run["tip"]
    for seg in segments(run):
        if seg.kind != "step":
            continue
        sl = slice(seg.i0, seg.i1)
        tip0 = tip[seg.i0, seg.axis]  # where the fingertip is (a stuck arm starts short of the last target)
        size = float(seg.start[seg.axis] + seg.offset[seg.axis] - tip0)
        if abs(size) < 1e-4:
            continue
        tt = t[sl] - t[seg.i0]
        keep = tt <= FIT_WINDOW
        progress = (tip[sl, seg.axis] - tip0) / size
        fit = fit_step(tt[keep], progress[keep]) if keep.sum() > 8 else {}
        out.append({"label": seg.label, "size_mm": size * 1e3, **fit})
    return out


def move_lags(run: dict) -> list[dict]:
    out = []
    t, tip, target = run["t"], run["tip"], run["target"]
    dt = float(np.median(np.diff(t)))
    for seg in segments(run):
        if seg.kind != "move":
            continue
        sl = slice(seg.i0, seg.i1)
        vt = np.gradient(target[sl, seg.axis], dt)
        vp = np.gradient(tip[sl, seg.axis], dt)
        if np.max(np.abs(vt)) < 1e-6:
            continue
        n = len(vt)
        lags = np.arange(0, min(n // 2, int(0.3 / dt)))
        corr = np.array([np.dot(vt[: n - k], vp[k:]) for k in lags])
        k = int(np.argmax(corr))
        if 0 < k < len(corr) - 1:  # parabolic peak: sub-sample lag
            a, b, c = corr[k - 1], corr[k], corr[k + 1]
            k = k + 0.5 * (a - c) / (a - 2 * b + c)
        out.append({"label": seg.label, "lag_ms": float(k * dt * 1e3), "peak_speed_mm_s": float(np.max(np.abs(vt)) * 1e3)})
    return out


def holds(run: dict) -> list[dict]:
    """Rest values at the end of each segment's hold."""
    out = []
    t, tip, target = run["t"], run["tip"], run["target"]
    for seg in segments(run):
        sl = slice(seg.i0, seg.i1)
        tt = t[sl]
        last = tt >= tt[-1] - HOLD_WINDOW
        err = (tip[sl] - target[sl])[last].mean(axis=0)
        row = {"label": seg.label, "err_mm": (err * 1e3).round(2).tolist(), "err_norm_mm": float(np.linalg.norm(err) * 1e3)}
        if run["q"] is not None and run["qd"] is not None:
            row["joint_speed_max"] = float(np.abs(run["qd"][sl][last]).max())
        if "tau_d" in run:
            w = (run["rs_t"] >= tt[-1] - HOLD_WINDOW) & (run["rs_t"] <= tt[-1])
            if w.any():
                row["tau_d"] = run["tau_d"][w].mean(axis=0).round(3).tolist()
                row["tau"] = run["tau"][w].mean(axis=0).round(3).tolist()
                row["dq_max"] = float(np.abs(run["dq"][w]).max())
        out.append(row)
    return out


def rest_torques(run: dict) -> dict:
    """Per joint, over all holds: the largest |tau_J_d| held at rest (lower bound of the breakaway
    friction, if the arm is still) and the spread of the held torque between holds."""
    rows = [h for h in holds(run) if "tau_d" in h]
    if not rows:
        return {}
    tau = np.array([h["tau_d"] for h in rows])
    return {"tau_d_abs_max": np.abs(tau).max(axis=0).round(3).tolist(), "tau_d_range": (tau.max(axis=0) - tau.min(axis=0)).round(3).tolist()}


def hysteresis(run: dict) -> list[dict]:
    """For `approaches` programmes (4 segments per axis): the same target held from below
    (end of segment 0) and from beyond (end of segment 2)."""
    segs = segments(run)
    t, tip = run["t"], run["tip"]
    out = []
    for g in range(0, len(segs) - 3, 4):
        a, c = segs[g], segs[g + 2]
        axis = a.axis
        target = (a.start + a.offset)[axis]
        if not np.isclose((c.start + c.offset)[axis], target, atol=1e-4):
            continue

        def rest(seg):
            sl = slice(seg.i0, seg.i1)
            last = t[sl] >= t[sl][-1] - HOLD_WINDOW
            return float(tip[sl, axis][last].mean())

        below, beyond = rest(a), rest(c)
        sign = np.sign(a.offset[axis])
        out.append(
            {
                "axis": "xyz"[axis],
                "short_from_below_mm": float(sign * (target - below) * 1e3),
                "short_from_beyond_mm": float(sign * (beyond - target) * 1e3),
                "deadband_mm": float(abs(beyond - below) * 1e3),
            }
        )
    return out


def timing(run_dir, stall_ms: float = 30.0) -> dict:
    """Loop timing of a run: lateness / state age percentiles, and each stall (a step period
    longer than `stall_ms`) with the garbage collection time logged on that step (``gc_ms``)."""
    obs = load_streams(run_dir)["obs"].sort_values("ts")
    ts = obs["ts"].to_numpy(dtype=float)
    period = np.diff(ts) * 1e3
    late, age = obs["lateness"].to_numpy() * 1e3, obs["state_age"].to_numpy() * 1e3
    gc_ms = obs["gc_ms"].to_numpy(dtype=float) if "gc_ms" in obs else np.full(len(obs), np.nan)
    gc_gen = obs["gc_gen"].to_numpy(dtype=float) if "gc_gen" in obs else np.full(len(obs), np.nan)
    success = obs["command_success_rate"].to_numpy(dtype=float) if "command_success_rate" in obs else np.full(len(obs), np.nan)
    stalls = []
    for i in np.flatnonzero(period > stall_ms):
        # a collection triggered while a step logs is counted at the next step or two: look around
        w = slice(max(i - 1, 0), min(i + 4, len(gc_ms)))
        j = w.start + int(np.nanargmax(gc_ms[w])) if np.isfinite(gc_ms[w]).any() else i + 1
        stalls.append(
            {
                "t": float(ts[i + 1] - ts[0]),
                "period_ms": float(period[i]),
                "gc_ms": float(gc_ms[j]),
                "gc_gen": int(gc_gen[j]) if np.isfinite(gc_gen[j]) else None,
            }
        )
    duration = float(ts[-1] - ts[0])
    state_hz = state_gap = np.nan
    streams = load_streams(run_dir, ["robot_state"])
    if "robot_state" in streams and "t_s" in streams["robot_state"] and len(streams["robot_state"]) > 1:
        stamps = np.sort(streams["robot_state"]["t_s"].to_numpy(dtype=float))  # the robot's clock
        state_hz = (len(stamps) - 1) / (stamps[-1] - stamps[0])
        state_gap = float(np.diff(stamps).max() * 1e3)
    return {
        "duration_s": duration,
        "late_ms_p99": float(np.percentile(late, 99)),
        "late_ms_max": float(late.max()),
        "state_age_ms_p99": float(np.percentile(age, 99)),
        "state_age_ms_max": float(age.max()),
        "stalls_per_min": 60.0 * len(stalls) / duration if duration > 0 else np.nan,
        "gc_full_per_min": 60.0 * float(np.sum(gc_gen == 2)) / duration if duration > 0 else np.nan,
        "gc_ms_max": float(np.nanmax(gc_ms)) if np.isfinite(gc_ms).any() else np.nan,
        # libfranka: fraction of the mini-PC's 1 kHz commands that reached the robot in time
        # (< 1: the server's link or real-time loop is failing; a reflex follows)
        "command_success_min": float(np.nanmin(success)) if np.isfinite(success).any() else np.nan,
        "command_success_low_s": float(np.sum(success < 0.95) * np.median(np.diff(ts))) if len(ts) > 1 else 0.0,
        # robot states recorded: rate and the longest gap between their stamps (missed messages)
        "robot_state_hz": state_hz,
        "robot_state_gap_ms_max": state_gap,
        "stalls": stalls,
    }


def timing_report(paths) -> None:
    runs = []
    for p in paths:
        runs += session_runs(p) if str(p).endswith(".json") else [Path(p)]
    for r in runs:
        m = timing(r)
        meta = json.loads((r / "metadata.json").read_text())
        head = {k: round(v, 2) for k, v in m.items() if k != "stalls"}
        print(f"{r.name} (gc {meta.get('gc_during_episode', 'on')}, recorder {meta.get('recorder', 'in_process')}): {head}")
        for st in m["stalls"]:
            print(f"    stall at {st['t']:6.2f} s: {st['period_ms']:5.0f} ms, gc around it {st['gc_ms']:6.1f} ms (generation {st['gc_gen']})")


def friction_check(run_dir, rest_s: float = 0.3, flip_nm: float = 0.05) -> dict:
    """The friction compensation in a run (R3 stages): how far each step got, and the term the server
    added (``friction_torque`` stream: effort = torque added, velocity = its joint velocity reference).

    - ``steps``: per step size (mm), the median final error (mm; distance to the target, so it includes
      any offset off the step's axis held from before the step) and the median fraction of the step
      made along its axis from where the fingertip started (``reached``: 1 = the whole step);
    - ``tau_f_max``: per joint, the largest |torque| added (Nm); ``tau_f_rest``: the mean |torque| over
      the last `rest_s` of every segment (on target: should fade to ~0 inside the deadband);
      ``qd_r_max``: the largest |joint velocity reference| (rad/s); ``flips_per_s_rest``: per joint,
      sign changes of the torque per second at rest (above `flip_nm`): the compensation hunting
      around the target (a push held one way outside the deadband does not flip); None without the stream.
    """
    run = load(run_dir)
    metrics = reach_metrics(run["streams"], run["meta"]).get("segments", [])
    spans = {s.index: s for s in segments(run)}
    by_size: dict[float, list] = {}
    for m in metrics:
        span = spans.get(m["segment"])
        if span is None or m["kind"] != "step" or not np.isfinite(m.get("final_error_mm", np.nan)):
            continue
        size = float(span.offset[span.axis])
        t, along = run["t"][span.i0 : span.i1], run["tip"][span.i0 : span.i1, span.axis]
        final = t >= t[-1] - FINAL_WINDOW
        reached = float(np.mean(along[final] - along[0]) / size) if abs(size) > 1e-6 else np.nan
        by_size.setdefault(round(abs(size) * 1e3, 2), []).append((m["final_error_mm"], reached))
    out = {
        "steps": {size: {"final_error_mm": float(np.median([e for e, _ in v])), "reached": float(np.nanmedian([r for _, r in v]))} for size, v in sorted(by_size.items())},
        "tau_f_max": None,
        "tau_f_rest": None,
        "qd_r_max": None,
        "flips_per_s_rest": None,
    }
    ft = run["streams"].get("friction_torque")
    if ft is not None and "effort_0" in ft:
        ft = ft.sort_values("ts")
        t = ft["ts"].to_numpy(dtype=float)
        effort = ft[[f"effort_{i}" for i in range(7)]].to_numpy(dtype=float)
        velocity = ft[[f"velocity_{i}" for i in range(7)]].to_numpy(dtype=float)
        rest = np.zeros(len(t), bool)
        for span in spans.values():
            end = run["t"][min(span.i1, len(run["t"])) - 1]
            rest |= (t > end - rest_s) & (t <= end)
        out["tau_f_max"] = np.round(np.abs(effort).max(axis=0), 3).tolist()
        out["tau_f_rest"] = np.round(np.abs(effort[rest]).mean(axis=0), 3).tolist() if rest.any() else None
        out["qd_r_max"] = np.round(np.abs(velocity).max(axis=0), 3).tolist()
        if rest.any():
            dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
            flips = []
            for j in range(7):
                sign = np.sign(effort[rest, j]) * (np.abs(effort[rest, j]) > flip_nm)
                sign = sign[sign != 0]
                flips.append(int(np.sum(sign[1:] != sign[:-1])))
            out["flips_per_s_rest"] = np.round(np.array(flips) / max(rest.sum() * dt, 1e-9), 2).tolist()
    return out


def friction_report(paths) -> None:
    """`friction_check` of every run, by condition (with the friction settings in effect)."""
    runs = []
    for p in paths:
        runs += session_runs(p) if str(p).endswith(".json") else [Path(p)]
    for r in runs:
        meta = json.loads((r / "metadata.json").read_text())
        params = meta.get("osc", {}).get("params", {})
        setting = f"friction on, scale {params.get('friction.scale')}" if params.get("friction.enabled") else "friction off"
        check = friction_check(r)
        print(f"\n{r.name} ({setting})")
        for size, s in check["steps"].items():
            print(f"  step {size:4.1f} mm: final error {s['final_error_mm']:.2f} mm, reached {100 * s['reached']:.0f} %")
        if check["tau_f_max"] is not None:
            print(f"  friction torque max |Nm|      {check['tau_f_max']}")
            print(f"  friction torque at rest |Nm|  {check['tau_f_rest']}")
            print(f"  velocity reference max rad/s  {check['qd_r_max']}")
            print(f"  sign flips at rest per s      {check['flips_per_s_rest']}")


# -- comparisons --------------------------------------------------------------------------------------


METRICS = ("rise_time_ms", "overshoot_pct", "settle_time_ms", "final_error_mm", "tracking_rms_mm", "cross_axis_peak_mm")


def segment_table(run_dir) -> list[dict]:
    run = load(run_dir)
    return reach_metrics(run["streams"], run["meta"]).get("segments", [])


def compare(run_dir, metrics=METRICS) -> str:
    """Per segment and metric: the robot run, then each sim counterpart."""
    columns = {"robot": segment_table(run_dir)}
    for variant, path in sim_runs(run_dir).items():
        columns[variant] = segment_table(path)
    names = list(columns)
    lines = [f"{'segment':16s} {'metric':18s} " + " ".join(f"{n:>10s}" for n in names)]
    for i, row in enumerate(columns["robot"]):
        for key in metrics:
            values = [columns[n][i].get(key, np.nan) if i < len(columns[n]) else np.nan for n in names]
            if all(not np.isfinite(v) for v in values):
                continue
            lines.append(f"{row['label']:16s} {key:18s} " + " ".join(f"{v:10.2f}" for v in values))
    return "\n".join(lines)


def condition_table(run_dirs, metrics=("rise_time_ms", "final_error_mm", "tracking_rms_mm", "cross_axis_peak_mm")) -> str:
    """Per segment: mean ± std over the repetitions of one condition."""
    tables = [segment_table(d) for d in run_dirs]
    n = min(len(tb) for tb in tables) if tables else 0
    lines = [f"{'segment':16s} " + " ".join(f"{k:>22s}" for k in metrics)]
    for i in range(n):
        cells = []
        for key in metrics:
            v = np.array([tb[i].get(key, np.nan) for tb in tables], dtype=float)
            v = v[np.isfinite(v)]
            cells.append(f"{v.mean():10.2f} ± {v.std():<9.2f}" if len(v) else f"{'-':>22s}")
        lines.append(f"{tables[0][i]['label']:16s} " + " ".join(cells))
    return "\n".join(lines)


def report(paths) -> None:
    runs = []
    for p in paths:
        runs += session_runs(p) if str(p).endswith(".json") else [Path(p)]
    by_condition: dict[str, list[Path]] = {}
    for r in runs:
        meta = json.loads((r / "metadata.json").read_text())
        by_condition.setdefault(meta.get("condition", r.name), []).append(r)
    for condition, dirs in by_condition.items():
        print(f"\n=== {condition}: {len(dirs)} run(s)")
        for d in dirs:
            print(f"  {d.name}: {summarize(d)}")
        print(condition_table(dirs))
        run = load(dirs[0])
        fits = [f for f in step_fits(run) if "wn" in f]
        if fits:
            print("step fits (first run):")
            for f in fits:
                print(f"  {f['label']:16s} wn {f['wn']:6.1f} rad/s  zeta {f['zeta']:5.2f}  delay {f['delay_ms']:5.1f} ms  reached {f['gain']:5.2f}")
        lags = move_lags(run)
        if lags:
            print("move lags (first run): " + ", ".join(f"{m['label']} {m['lag_ms']:.0f} ms" for m in lags))
        hyst = hysteresis(run)
        if hyst:
            print("hysteresis (first run): " + ", ".join(f"{h['axis']} {h['deadband_mm']:.2f} mm" for h in hyst))
        rest = rest_torques(run)
        if rest:
            print(f"held torque at rest |tau_J_d| max per joint [Nm]: {rest['tau_d_abs_max']}")
        for d in dirs:
            if sim_runs(d):
                print(f"\n{d.name} vs its sim counterparts:\n{compare(d)}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--timing":
        timing_report(sys.argv[2:])
    elif sys.argv[1] == "--friction":
        friction_report(sys.argv[2:])
    else:
        report(sys.argv[1:])
