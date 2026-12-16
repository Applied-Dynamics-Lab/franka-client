"""Template experiment: move the end effector along each axis and back, one run per condition.

Copy this folder, rename it, then change the parameters and `run_condition`.

    pixi run -e humble python experiments/<your_exp>/run.py

Each condition is recorded as one run in $FRANKA_DATA_DIR/<this folder>/<NAME>_<condition>_<date>_<time>/ (never
overwritten), summarized right after it ends. The session_<NAME>_<date>_<time>.json next to them lists the
runs of this invocation; give it to analyze.py (or load it in a notebook) to compare them.
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
from analyze import summarize
from arm_client.paths import data_dir
from arm_client.robot import Robot

# --- Parameters ---------------------------------------------------------------------------------
NAME = "template"
CONDITIONS = ["x", "y", "z"]  # one run per condition: here, the axis to move along
DISTANCE = 0.05  # (m) how far to move along the axis
SPEED = 0.05  # (m/s) end-effector speed
NOTES = "template experiment"  # free text saved with every run

HERE = Path(__file__).resolve().parent
DATA_DIR = data_dir(HERE.name, fallback=HERE / "data")  # $FRANKA_DATA_DIR/<this folder>; unset: ./data (ignored by git)


def run_condition(robot: Robot, condition: str, run) -> None:
    """What the robot does in one run. `run.log(stream, values)` adds your own samples."""
    start = robot.end_effector_pose.position
    axis = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, -1.0]}[condition]
    run.log("event", {"label": "out"})
    robot.move_to(position=start + DISTANCE * np.array(axis), speed=SPEED)
    run.log("event", {"label": "back"})
    robot.move_to(position=start, speed=SPEED)


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session = {"name": NAME, "started": stamp, "notes": NOTES, "runs": []}
    session_file = DATA_DIR / f"session_{NAME}_{stamp}.json"

    robot = Robot(namespace="fr3")
    robot.wait_until_ready()
    try:
        robot.home()
        for condition in CONDITIONS:
            params = {"condition": condition, "distance_m": DISTANCE, "speed_m_s": SPEED}
            with robot.record(f"{NAME}_{condition}_{stamp}", output_dir=DATA_DIR, notes=NOTES, metadata=params) as run:
                run_condition(robot, condition, run)
            session["runs"].append(run.run_dir.name)
            print(f"[{condition}] {run.summary()} -> {run.run_dir}")
            print(f"[{condition}] {summarize(run.run_dir)}")
        robot.home()
    finally:
        if session["runs"]:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            session_file.write_text(json.dumps(session, indent=2))
            print(f"Session: {session_file}")
        robot.shutdown()


if __name__ == "__main__":
    main()
