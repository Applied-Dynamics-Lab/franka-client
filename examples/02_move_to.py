"""Home the robot"""

from arm_client.robot import Robot

from arm_client import CONFIG_DIR

# robot = Robot()
robot = Robot(namespace="fr3")
robot.wait_until_ready(timeout=2.0)

# -- Switch to a cartesian controller
# cartesian_impedance_controller, osc_controller

# # osc_controller
# robot.controller_switcher_client.switch_controller("osc_controller")
# robot.osc_controller_parameters_client.load_param_config(file_path=CONFIG_DIR / "controllers" / "osc" / "default.yaml")

# fr3_pose_controller
robot.controller_switcher_client.switch_controller("fr3_pose_controller")
robot.fr3_pose_controller_parameters_client.load_param_config(
    file_path=CONFIG_DIR / "controllers" / "fr3_pose" / "default.yaml"
)


# -- Move
position = [0.4, 0.2, 0.5]  # x, y, z in meters
robot.move_to(position=position, speed=0.05)

print("Done")
robot.shutdown()
