# Franka Client

The client runs on your computer and talks to the Franka server (the mini-PC next to the robot)
over ROS 2. You use it from Python (`arm_client.robot.Robot`) or from the terminal (`fr3`), and
you never need to touch ROS directly.

For installation, see the [getting started guide](../getting-started.md#4-setup-the-client).
Every command below runs inside the pixi environment: prefix it with `pixi run -e humble`, or
open a shell with `pixi shell -e humble` first.

## From the terminal

```bash
fr3 status                          # joints, end-effector pose, active controller
fr3 home                            # move to the home joints
fr3 move 0.4 0.0 0.3                # end effector to a position [m], same orientation
fr3 move 0.4 0.0 0.3 --rpy 180 0 0  # ... and orientation (roll, pitch, yaw in degrees)
fr3 move-joints 0 -45 0 -135 0 90 45 --deg
fr3 teleop                          # drag a gizmo at http://localhost:8080, the robot follows
fr3 record --name trial             # record the robot's state until Ctrl-C
fr3 controllers                     # list the controllers
fr3 switch fr3_pose_controller      # activate one

fr3 fk 0 -45 0 -135 0 90 45 --deg   # end-effector pose at these joints (no robot needed)
fr3 ik 0.4 0.0 0.3 --rpy 180 0 0    # joints that reach this pose (no robot needed)
```

Commands that move the robot print the move and wait for Enter (`--yes` skips the question).
`fr3 <command> --help` lists the options.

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

A run is written to `data/runs/<name>/`: `samples.mcap` (opens in [Foxglove](https://foxglove.dev))
and `metadata.json` (your notes and metadata, the active controller, the start joints, the git
commit). Recorded streams: `joint_states`, `ee_pose`, `ee_wrench`, `target_pose`, plus
`robot_state` with `robot_state=True`. Each stream keeps its own sample times (`ts`, seconds
since the start; `t_s`, the message's ROS stamp): they do not line up between streams. An
existing run is never overwritten.

### Teleoperation from the browser

```python
from arm_client.teleop import ViserTeleop

teleop = ViserTeleop(robot)
teleop.start()      # open http://localhost:8080 and drag the gizmo
teleop.wait()       # until Ctrl-C
teleop.stop()       # the robot holds where it is
```

The gizmo's pose goes to `fr3_pose_controller`, which moves smoothly toward it within the
speed limits and workspace box of `configs/controllers/fr3_pose/default.yaml`. The panel has
Hold, Snap gizmo to robot and Home.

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
