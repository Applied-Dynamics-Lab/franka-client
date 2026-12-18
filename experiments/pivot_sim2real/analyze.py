"""Analysis of the sim2real runs (fr3_gym): loop timing and tracking, per run.

    pixi run -e humble python experiments/pivot_sim2real/analyze.py $FRANKA_DATA_DIR/pivot_sim2real/session_<...>.json
    pixi run -e humble python experiments/pivot_sim2real/analyze.py $FRANKA_DATA_DIR/pivot_sim2real/<run_dir> [<run_dir> ...]

Runs written by `FR3Env` have the streams ``action`` (``target``, ``phase``, ...) and ``obs``
(``fingertip``, ``joint_q``, ``flange_wrench``, ``lateness``, ``state_age``, ...), one sample of
each per control step, as contact_lab's simulated runs. The sim comparison of the reach test is
contact_lab's own (adl-python, isaaclab env):

    python projects/nonprehensile/scripts/reach_test.py --compare sim <robot run dir>

Only experiment_logger, numpy and pandas are needed (no ROS).
"""

import json
import sys
from pathlib import Path

import numpy as np
from experiment_logger import load_streams


def load_session(session_file: str | Path) -> list[Path]:
    session_file = Path(session_file)
    return [session_file.parent / name for name in json.loads(session_file.read_text())["runs"]]


def _xyz(frame, name: str) -> np.ndarray:
    return frame[[f"{name}_{i}" for i in range(3)]].to_numpy(dtype=float)


def summarize(run_dir: str | Path) -> dict[str, float]:
    """Loop timing (is the 1 kHz state fresh, is the loop on time) and fingertip tracking."""
    data = load_streams(run_dir)
    sent, obs = data["action"].sort_values("ts"), data["obs"].sort_values("ts")
    n = min(len(sent), len(obs))
    target, tip = _xyz(sent, "target")[:n], _xyz(obs, "fingertip")[:n]
    error = np.linalg.norm(tip - target, axis=1)
    dt = np.diff(obs["ts"].to_numpy())
    out = {
        "steps": n,
        "duration_s": float(obs["ts"].iloc[-1] - obs["ts"].iloc[0]) if n > 1 else 0.0,
        "period_ms_mean": float(1e3 * dt.mean()) if len(dt) else np.nan,
        "period_ms_max": float(1e3 * dt.max()) if len(dt) else np.nan,
        "lateness_ms_p99": float(1e3 * np.percentile(obs["lateness"], 99)),
        "state_age_ms_p99": float(1e3 * np.percentile(obs["state_age"], 99)),
        "command_success_rate_min": float(obs["command_success_rate"].min()),
        # the error includes the controller lag behind a moving target: compare with the sim
        "tip_error_mm_rms": float(1e3 * np.sqrt(np.mean(error**2))),
        "tip_error_mm_max": float(1e3 * error.max()),
        "force_N_max": float(obs["force_norm"].max()),
    }
    events = data.get("event")
    if events is not None and "reason" in events:
        reasons = events["reason"].dropna()
        out["aborted"] = str(reasons.iloc[0]) if len(reasons) else ""
    return out


def main() -> None:
    paths = []
    for arg in sys.argv[1:]:
        paths += load_session(arg) if arg.endswith(".json") else [Path(arg)]
    if not paths:
        sys.exit(__doc__)
    for run_dir in paths:
        summary = summarize(run_dir)
        print(run_dir.name)
        for key, value in summary.items():
            print(f"  {key:26s} {value:.3f}" if isinstance(value, float) else f"  {key:26s} {value}")


if __name__ == "__main__":
    main()
