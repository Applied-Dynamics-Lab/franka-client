"""Record a run: move the robot, log your own events, load the data back.

The run is written to $FRANKA_DATA_DIR/runs/<name>/ (unset: data/runs/; replay it with
`pixi run -e humble viz`; metadata.json holds the parameters). A run is never overwritten: a second "square" run becomes "square_2".
"""

from arm_client.robot import Robot
from experiment_logger import load_streams

SIDE = 0.10  # (m) side of the square traced by the end effector
DEPTH = 0.05  # (m) how far below the start the square is

robot = Robot(namespace="fr3")
robot.wait_until_ready()
robot.home()

start = robot.end_effector_pose.position
corners = [start + [0, 0, -DEPTH], start + [SIDE, 0, -DEPTH], start + [SIDE, SIDE, -DEPTH], start + [0, SIDE, -DEPTH]]

with robot.record("square", notes="square at 5 cm/s", metadata={"side_m": SIDE, "depth_m": DEPTH}) as run:
    for i, corner in enumerate([*corners, corners[0]]):
        run.log("event", {"corner": i})
        robot.move_to(position=corner, speed=0.05)
print(f"Recorded {run.summary()} -> {run.run_dir}")

robot.home()
robot.shutdown()

# -- Load it back: one pandas DataFrame per stream, "ts" is the run clock [s]
data = load_streams(run.run_dir)
ee = data["ee_pose"]
print(ee[["ts", "pose.position.x", "pose.position.y", "pose.position.z"]].describe())
