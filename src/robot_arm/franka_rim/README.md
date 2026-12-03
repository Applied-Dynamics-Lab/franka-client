# franka_rim
ROS 2 package to compute the Reduced Interface Model (RIM) for the Franka Research 3 arm.

## Nodes
- franka_model_node: Computes and publishes the robot model (mass matrix, coriolis, etc.)
- franka_rim_node: Computes and publishes the RIM based on the robot model

The launch files of the delayed-RIM pipeline were removed with the Inverse3 ROS node they
needed (kept on the `archive/legacy-ros-packages` branch). Haptic teleoperation with RIM now runs
through `fr3_teleop` (`python/fr3_haptic`).


