# Franka Client

The client runs on your computer and talks to the Franka server (the mini-PC next to the robot)
over ROS 2. You use it from Python (`arm_client.robot.Robot`) or from the terminal (`fr3`), and
you never need to touch ROS directly.

For installation and starting the server, see the [getting started guide](../getting-started.md#4-set-up-the-client).
Every command below runs inside the pixi environment: prefix it with `pixi run -e humble`, or
open a shell with `pixi shell -e humble` first.

| I want to... | Go to |
|---|---|
| Move the robot or check its state from a terminal | [From the terminal](#from-the-terminal) |
| Write a script | [From Python](#from-python) |
| Run an experiment and keep its data | [Your own experiment](your-experiment.md) |
| Move the robot by hand from a browser | [Teleoperation from the browser](#teleoperation-from-the-browser) |
| Haptic teleoperation (Inverse3) | [Haptic Teleoperation](haptic-teleop.md) (`haptic` environment) |

## From the terminal

```bash
fr3 status                          # active controller, joints, end-effector pose, external force
fr3 home                            # move to the home joints (--duration 4 to go slower)
fr3 move 0.4 0.0 0.3                # end effector to a position [m], same orientation
fr3 move 0.4 0.0 0.3 --rpy 180 0 0  # ... and orientation (roll, pitch, yaw in degrees)
fr3 move-joints 0 -45 0 -135 0 90 45 --deg   # degrees; radians without --deg
fr3 teleop                          # drag a gizmo at http://localhost:8080, the robot follows
fr3 record --name trial             # record the robot's state until Ctrl-C (or --seconds 10)
fr3 controllers                     # list the controllers
fr3 switch fr3_pose_controller      # activate one

fr3 fk 0 -45 0 -135 0 90 45 --deg   # end-effector pose at these joints (no robot needed)
fr3 ik 0.4 0.0 0.3 --rpy 180 0 0    # joints that reach this pose (no robot needed)
```

`fr3 <command> --help` lists the options (speeds, durations, ...).

**What is checked before the robot moves**

- Commands that move the robot print the move and wait for **Enter**; anything else cancels
  (`--yes` skips the question, for scripts).
- `move-joints` refuses targets outside the joint limits; `move` refuses poses the arm cannot
  reach (no IK solution). Both say why, and nothing moves.
- `home`, `move-joints` and `move` switch to `joint_trajectory_controller` themselves; `teleop`
  switches to `fr3_pose_controller`. Nothing else switches controllers behind your back.

## From Python

```python
from arm_client.robot import Robot

robot = Robot(namespace="fr3")
robot.wait_until_ready()           # always, before anything else

robot.home()
print(robot.end_effector_pose)     # measured pose (position [m], orientation)
print(robot.q)                     # joint positions [rad]

robot.move_to(position=[0.4, 0.1, 0.3], speed=0.05)   # end effector, keeps its orientation
robot.move_to_joints([0, -0.8, 0, -2.4, 0, 1.6, 0.8])  # joints [rad]

robot.shutdown()
```

### Moving

| Method | What it does | Controller |
|---|---|---|
| `home()` | Home joints (`config.home_config`) | `joint_trajectory_controller` (switched to) |
| `move_to_joints(q, duration=None)` | Joint positions; refuses targets outside the joint limits | `joint_trajectory_controller` (switched to) |
| `move_to(position=..., pose=..., speed=...)` | End-effector pose | depends on the active one, see below |
| `set_target(pose=...)` | Pose target, returns at once | tracking controllers (`fr3_pose_controller`, `osc_controller`) |
| `jog(linear, angular)` / `stop_jog()` | End-effector velocity | `fr3_pose_controller` |

`move_to` uses the active controller: with a joint controller it solves IK along a straight
line and executes the joint trajectory (most accurate); with `fr3_pose_controller` it sends the
goal and waits; with other Cartesian controllers it streams interpolated targets. Switch with
`robot.controller_switcher_client.switch_controller(name)`.

### Kinematics (nothing moves)

```python
pose = robot.fk()                        # end-effector pose from the model, current joints
pose = robot.fk(robot.config.home_config)
q = robot.ik(position=[0.4, 0.0, 0.3])   # joints for a position, current orientation
q = robot.ik(pose=pose)                  # raises RuntimeError if unreachable
```

`ik` returns the solution closest to the current joints (the arm has 7 joints for a 6-DoF
pose). `FR3Kinematics` in `arm_client.planning.kinematics` does the same without a robot.

### Recording an experiment

```python
with robot.record("pick", notes="no payload", metadata={"speed": 0.05}) as run:
    robot.move_to(position=[0.4, 0.0, 0.3])
    run.log("event", {"phase": 1})       # your own values, same clock

from experiment_logger import load_streams
data = load_streams(run.run_dir)         # one pandas DataFrame per stream
```

A run is written to `$FRANKA_DATA_DIR/runs/<name>/` (your data folder; unset: `data/runs/` in the
current folder; `output_dir=` to choose): `samples.mcap` (replay it with the
[run viewer](../packages/fr3-viz.md), or open it in [Foxglove](https://foxglove.dev)) and `metadata.json` (your notes and metadata, the active controller, the start joints, the git
commit). Recorded streams: `joint_states`, `ee_pose`, `ee_wrench`, `target_pose`, plus
`robot_state` with `robot_state=True` (every message: 1 kHz). Topics are kept at `rate_hz`
(100 Hz by default). Each stream keeps its own sample times (`ts`, seconds since the start;
`t_s`, the message's ROS stamp): they do not line up between streams. An existing run is never
overwritten.

The run is recorded by a separate process (it starts in 1–2 s, once every topic flows), so decoding and
writing never pause your script: what you `run.log()` is sent to it. `process=False` records in
your own process instead (and keeps the robot state at `rate_hz`).

These defaults (`rate_hz`, `robot_state`, `robot_state_rate_hz`, `process`) come from the robot config's
`RecordingConfig`, so a script can set them once, at the top; an argument to `record()` still overrides
them for one run:

```python
from arm_client.recording import RecordingConfig
from arm_client.robot_config import FR3Config

RECORDING = RecordingConfig(rate_hz=200.0, robot_state=True, robot_state_rate_hz=200.0)
robot = Robot(namespace="fr3", robot_config=FR3Config(recording=RECORDING))
with robot.record("sweep", metadata={"speed": 0.1}) as run:   # 200 Hz, robot state included
    ...
```

### Teleoperation from the browser

```python
from arm_client.teleop import ViserTeleop

teleop = ViserTeleop(robot)
teleop.start()      # open http://localhost:8080 and drag the gizmo
teleop.wait()       # until Ctrl-C
teleop.stop()       # the robot holds where it is
```

Or from the terminal: `fr3 teleop`.

The gizmo's pose is sent to `fr3_pose_controller` as a pose target, at most 30 times a second and
only when the gizmo moved (by more than 0.5 mm or 0.3°). The controller plans a smooth
(jerk-limited) move from where the robot is to every new target, so the robot follows the gizmo
without stopping and starting. Limits, in `configs/controllers/fr3_pose/default.yaml`:

- speed: 0.1 m/s and 1 rad/s;
- workspace box: x 0.2–0.7 m, y −0.4–0.4 m, z 0.05–0.7 m. Targets outside are clipped onto the
  box: the small frame in the 3D view shows the target actually sent.

The **Teleoperation** panel:

| Control | What it does |
|---|---|
| **Hold** | The robot holds where it is; the gizmo is ignored. Unticking it resumes from where the robot is, not from where the gizmo was left. |
| **Snap gizmo to robot** | Puts the gizmo back on the end effector. |
| **Home** | Homes the robot (`joint_trajectory_controller`), then resumes teleoperation from there. |

`teleop.stop()` (Ctrl-C with `fr3 teleop`) leaves the robot holding where it is.

### Examples

[`examples/`](https://github.com/Applied-Dynamics-Lab/franka-client/tree/main/examples) has a
script per task; its README says which one to start from. For your own experiment, start from
`experiments/_template/`: see [Your own experiment](your-experiment.md).

## Debugging in VS Code

1. After building, update the env variables
    ```bash
    pixi run -e humble gen-vscode-env
    ```

2. In the launch config
    ```json
    {
        "python": "${workspaceFolder}/.pixi/envs/humble/bin/python",
        "envFile": "${workspaceFolder}/.vscode/.env.humble"
    }
    ```
