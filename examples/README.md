# Examples

Run any of them with `pixi run -e humble python examples/<file>.py`, with the server running
on the Franka PC. Each one starts from where the robot is: home it first (`fr3 home`) if unsure.

Many of these are also one-line terminal commands: `fr3 --help` lists them.

For your own experiment (parameters, one run per condition, analysis), start from
[`experiments/_template/`](../experiments/_template/README.md) instead.

| I want to... | Example | Terminal |
|---|---|---|
| Home the robot | [00_home.py](00_home.py) | `fr3 home` |
| See where the robot is | | `fr3 status` |
| Move to joint positions, use FK / IK | [11_joints_and_kinematics.py](11_joints_and_kinematics.py) | `fr3 move-joints`, `fr3 fk`, `fr3 ik` |
| Move the end effector to a position | [02_move_to.py](02_move_to.py) | `fr3 move X Y Z` |
| Record an experiment and load the data | [10_record.py](10_record.py) | `fr3 record` |
| Drive the robot from the browser | [teleop/01_viser_teleop.py](teleop/01_viser_teleop.py) | `fr3 teleop` |
| Jog the end effector (velocity) | [09_jog.py](09_jog.py) | |
| Follow a Cartesian trajectory | [07_follow_trajectory.py](07_follow_trajectory.py) (fr3_pose_controller), [07b_follow_trajectory_osc.py](07b_follow_trajectory_osc.py) (osc_controller) | |
| Chain moves and actions | [08_execute_sequence.py](08_execute_sequence.py) | |
| Trace a figure eight | [03_figure_eight.py](03_figure_eight.py) | |
| Use the gripper | [04_gripper.py](04_gripper.py), [05_gripper_advanced.py](05_gripper_advanced.py), [06_gripper_blocking_demo.py](06_gripper_blocking_demo.py) | |
| Switch controller and load its parameters | [01_switch_controller.py](01_switch_controller.py) | `fr3 controllers`, `fr3 switch NAME` |
| Haptic teleoperation (Inverse3) | see [python/fr3_haptic](../python/fr3_haptic/README.md) | `fr3_teleop` |

Controller parameters (speed limits, gains, workspace box) are in [configs/controllers/](../configs/controllers/).
