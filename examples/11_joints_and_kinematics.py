"""Joint moves and kinematics: where the end effector is for some joints, and the reverse.

fk and ik only use the robot model (nothing moves); move_to_joints moves the robot through
joint_trajectory_controller. The same tools are in the terminal: `fr3 fk ...`, `fr3 ik ...`,
`fr3 move-joints ...`.
"""

import numpy as np
from arm_client.robot import Robot

robot = Robot(namespace="fr3")
robot.wait_until_ready()

# -- Forward kinematics: the end-effector pose at the current joints, and at others
print("measured:", robot.end_effector_pose.position)
print("model   :", robot.fk().position)  # fk() defaults to the current joints
home = robot.fk(robot.config.home_config)
print("at home :", home.position)

# -- Inverse kinematics: joints that put the end effector 10 cm lower, same orientation
target = robot.end_effector_pose
target.position = target.position + [0.0, 0.0, -0.10]
q = robot.ik(pose=target)  # raises RuntimeError if the pose cannot be reached
print("joints  :", np.round(np.degrees(q), 1), "deg")

# -- Move there in joint space, then back home
robot.move_to_joints(q, duration=3.0)
print("reached :", robot.end_effector_pose.position)
robot.move_to_joints(robot.config.home_config)  # duration from the largest joint travel

robot.shutdown()
