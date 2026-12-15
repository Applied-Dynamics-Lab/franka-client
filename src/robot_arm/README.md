# robot_arm
Collection of ros2 packages to control robotic arms using python.

Supported arms:
- Franka Research 3
- Vectis?


## Packages
- `robot_arm_interface`: High level controllers
- `robot_arm_client`: To call the commands of the interface
- `robot_arm_bringup`: Launch files
- `fr3_controllers`: `ros_control` controllers 
- `arm_interfaces`: Message, action and service files
- `isaac_sim_ros`: To convert joint names between Isaac Sim and Franka URDF model
- `franka_rim`: To compute the RIM of the FR3

## Installation




## Controllers
### OSC Controller
`osc_controller` takes pose targets on `/fr3/target_pose` (`geometry_msgs/msg/PoseStamped`, `base` frame).
See the [Franka Server docs](../../docs/franka-server/franka-server.md#starting-the-server) to switch to it
and send a target.

To view torques
```bash
ros2 topic echo /franka_robot_state_broadcaster/robot_state --field measured_joint_state.effort
```