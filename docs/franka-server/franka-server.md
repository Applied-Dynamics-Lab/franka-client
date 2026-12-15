# Franka Server
The *Franka Server* consists of group of ROS2 nodes sending the low level torque commands to the *Franka Controller*. 
The main component is the ros2 controller.
The server is installed under `~/franka-server` on the franka PC (user `franka`), with [pixi](https://pixi.sh):
ROS 2 and all the libraries live inside that folder. Run commands with `pixi run ...`, or open a shell with
ROS already sourced with `pixi shell` (from `~/franka-server`). See [Server Commands](#server-commands).

!!! hint "Resources"

    - [franka-server: GitHub Repo](https://github.com/Applied-Dynamics-Lab/franka-server)

See also:

- [Server Setup and Installation](./installation.md): Initial setup of the Franka and server

## Logging In
The server runs on the *Franka PC* (`192.168.1.2`), as the shared user `franka`.

- **SSH** (recommended): set up your laptop as in [Getting Started](../getting-started.md#1-connect-to-the-franka-pc-server),
  with the user `franka` in your `~/.ssh/config`:

    ```
    Host franka-pc
        HostName 192.168.1.2
        User franka
        IdentityFile ~/.ssh/id_ed25519
        ForwardX11 yes
        ForwardX11Trusted yes
        LocalForward 8443 10.69.54.223:443   # Desk at https://localhost:8443/desk/
    ```

    ```
    ssh franka-pc
    # pwd: See note on PC
    ```

- **Physically**: log in as `franka` on the monitor connected to the Franka PC.

The `franka` account has `sudo` and is in the `realtime` group. It is shared: commits made on the PC
use its global git config.

## Starting the Server
1. Launch the server

    ```
    cd ~/franka-server
    pixi run launch
    # Runs: ros2 launch franka_server franka.launch.py hw_type:=real robot_ip:=$FR3_IP use_rviz:=false
    ```

    `FR3_IP` defaults to `10.69.54.223` and `ROS_DOMAIN_ID` to `1` (same as the clients).
    `pixi run launch 10.69.54.223 true` also opens RViz, and `pixi run launch-fake` starts the server
    without the robot (mock hardware).

    The launch file is [`franka_server/launch/franka.launch.py`](https://github.com/Applied-Dynamics-Lab/franka-server/blob/main/franka_server/launch/franka.launch.py),
    and the controllers are configured in [`franka_server/config/controllers.yaml`](https://github.com/Applied-Dynamics-Lab/franka-server/blob/main/franka_server/config/controllers.yaml).
    It starts, in the `/fr3` namespace:

    - `ros2_control_node`: the controller manager, connected to the robot through `franka_hardware`
    - active controllers: `joint_trajectory_controller`, plus the `joint_state_broadcaster`,
      `pose_broadcaster` (`/fr3/current_pose`), `twist_broadcaster` (`/fr3/current_twist`) and
      `franka_robot_state_broadcaster`
    - loaded but inactive: `osc_controller`, `joint_space_controller`,
      `fr3_pose_controller` and the `crisp_*` controllers
    - the gripper node (`franka_gripper`), `robot_state_publisher` and `joint_state_publisher`

2. The robot holds its current position (`joint_trajectory_controller`). To switch to another controller:

    ```
    cd ~/franka-server && pixi shell
    ros2 control list_controllers -c /fr3/controller_manager
    ros2 control switch_controllers -c /fr3/controller_manager \
        --deactivate joint_trajectory_controller --activate osc_controller
    ```

    With an impedance controller (`osc_controller`, `crisp_cartesian_impedance_controller`) active,
    you can push the robot around and feel the force of the 'control spring'.

3. You can look at the available topics and robot information
    ```
    ros2 topic list
    ros2 topic echo /fr3/current_pose
    ```

    !!! warning "Communication Constraints"
    
        When too many packets to the controller are dropped, the server is shut down.. just restart it!

4. With `osc_controller` active, you can send pose targets on `/fr3/target_pose`
   (`geometry_msgs/msg/PoseStamped`, in the `base` frame). Start from the current pose
   (`ros2 topic echo --once /fr3/current_pose`) and only change the position by a few centimetres:

    ```
    ros2 topic pub --once /fr3/target_pose geometry_msgs/msg/PoseStamped \
        "{header: {frame_id: base}, pose: {position: {x: ..., y: ..., z: ...}, orientation: {x: ..., y: ..., z: ..., w: ...}}}"
    ```

    !!! TIP "Big position steps"
    
        Watch out sending big position steps, the gains are set pretty high. Safeties will shut it down though if the joint velocities/torques, end-effector position or even contact forces reach certain threshold


## Server Commands
All commands are run from `~/franka-server` (list them with `pixi task list`):

| Command                       | What it does                                                          |
|-------------------------------|-----------------------------------------------------------------------|
| `pixi run launch [ip] [rviz]` | Start the server on the real robot                                    |
| `pixi run launch-fake [rviz]` | Start the server with mock hardware                                   |
| `pixi run build`              | Fetch the source dependencies and build everything with colcon        |
| `pixi run build-pkg <pkgs>`   | Rebuild only some packages, e.g. `pixi run build-pkg fr3_controllers` |
| `pixi run deps`               | Clone the source dependencies listed in `deps.repos` into `deps/`     |
| `pixi run clean`              | Remove `build/`, `install/`, `log/`                                   |
| `pixi run example <name>`     | Run a [libfranka example](installation.md#testing-libfranka) against `$FR3_IP` |
| `pixi shell`                  | Open a shell with ROS and the server sourced (`ros2`, `colcon`, ...)  |

## Accessing the Source Code
To modify/read the source code, we recommend using 
[remote development using SSH VsCode functionality](https://code.visualstudio.com/docs/remote/ssh).

This way, you can open, modify and build the code on the FrankaPC from your machine. 

After modifying the code, rebuild from `~/franka-server`:

```
pixi run build                      # everything (only recompiles what changed)
pixi run build-pkg fr3_controllers  # or only some packages
```

Python files, launch files and configs are symlinked (`--symlink-install`), so changing them needs no rebuild.
See [How the build works](installation.md#how-the-build-works).


## Available Controllers
The low level controllers are implemented in the Franka Server using 
[ros2 control](https://control.ros.org/rolling/index.html).
See the [controllers page](controllers.md) for the list of all available controllers. 



## Simulation Setup
*Eventually, it would be nice to have a simulated environment of the arm in IsaacSim, wip*

!!! hint "Resources"

    - [IsaacSim Documentation](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/index.html)
    - [IsaacSim API](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/py/index.html)

1. [Install Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/installation/index.html)
...