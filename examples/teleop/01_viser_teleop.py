#!/usr/bin/env python3
"""Teleoperate the end effector from a web browser.

Open http://localhost:8080 and drag the gizmo: the robot follows it through fr3_pose_controller
(jerk-limited, within the workspace box of configs/controllers/fr3_pose/default.yaml). The
"Teleoperation" panel has Hold, Snap gizmo to robot and Home. Ctrl-C to stop: the robot holds
where it is.
"""

from arm_client.robot import Robot
from arm_client.teleop import ViserTeleop

robot = Robot(namespace="fr3")
robot.wait_until_ready()

teleop = ViserTeleop(robot)
teleop.start()
print("Teleoperation running: open http://localhost:8080 (Ctrl-C to stop)")
try:
    teleop.wait()
except KeyboardInterrupt:
    pass
finally:
    teleop.stop()
    robot.shutdown()
