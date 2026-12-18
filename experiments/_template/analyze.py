"""Analysis of the template experiment: used by run.py after each run, and on its own.

    pixi run -e humble python experiments/<your_exp>/analyze.py $FRANKA_DATA_DIR/<your_exp>/session_<...>.json
    pixi run -e humble python experiments/<your_exp>/analyze.py $FRANKA_DATA_DIR/<your_exp>/<run_dir> [<run_dir> ...]

In a notebook: `from analyze import load_session, summarize`. Only experiment_logger and
pandas are needed (no ROS), so it also runs on a laptop with
`pip install "experiment_logger @ git+https://github.com/Applied-Dynamics-Lab/experiment-logger"`.

Streams recorded by `robot.record()`: joint_states, ee_pose, ee_wrench, target_pose, plus your
own (`run.log`). Each is a DataFrame with `ts` (run clock, s) and one column per field
(`pose.position.x`, `wrench.force.z`, `position_3`, ...). Streams have their own sample times:
do not assume they line up.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from experiment_logger import load_streams

HERE = Path(__file__).resolve().parent


def load_session(session_file: str | Path) -> list[Path]:
    """The run directories listed in a session file."""
    session_file = Path(session_file)
    runs = json.loads(session_file.read_text())["runs"]
    return [session_file.parent / name for name in runs]


def summarize(run_dir: str | Path) -> dict[str, float]:
    """A few numbers per run: duration, end-effector path length, peak external force."""
    data = load_streams(run_dir)
    out: dict[str, float] = {}
    ee = data.get("ee_pose")
    if ee is not None and len(ee) > 1:
        xyz = ee[["pose.position.x", "pose.position.y", "pose.position.z"]].to_numpy()
        out["duration_s"] = float(ee["ts"].iloc[-1] - ee["ts"].iloc[0])
        out["path_mm"] = float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum() * 1e3)
    wrench = data.get("ee_wrench")
    if wrench is not None and len(wrench) > 0:
        force = wrench[["wrench.force.x", "wrench.force.y", "wrench.force.z"]].to_numpy()
        out["peak_force_N"] = float(np.linalg.norm(force, axis=1).max())
    return {k: round(v, 3) for k, v in out.items()}


def main(args: list[str]) -> None:
    if not args:
        sys.exit(__doc__)
    runs: list[Path] = []
    for arg in args:
        runs += load_session(arg) if arg.endswith(".json") else [Path(arg)]
    table = pd.DataFrame([{"run": run.name, **summarize(run)} for run in runs])
    print(table.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
