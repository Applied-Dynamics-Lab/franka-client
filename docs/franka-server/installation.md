# Installation
Page on how to install and run the franka server on the mini PC.

!!! tip "Glossary"
  
    - **Franka Control** / **Controller**: Black Box on the table
    - **Franka PC** / **Desktop**: Franka PC on the ground
    - **Franka Desk**: Web app to control the robot
    - **franka-server**: Set of ros2 nodes to publish the robot states and send position commands. Running on the *Franka PC*.

## Network Setup
<figure markdown="span">
  ![test](../media/figures/network_architecture.png){ width="500" }
  <figcaption>Network Setup</figcaption>
</figure>

TODO: Steps to set up network

## Installation
Everything is installed as the `franka` user, in `~/franka-server`, with [pixi](https://pixi.sh).
Nothing is installed system-wide: ROS 2 Humble and all libraries live inside the repository
(see [How the build works](#how-the-build-works)).

1. Real-time permissions (once, needs sudo)

    The real-time kernel and the `realtime` group are already set up on the Franka PC
    ([Franka installation guide](https://frankarobotics.github.io/docs/installation_linux.html)).
    The user only has to be in the group:

    ```
    sudo usermod -aG realtime franka   # then log out and back in (and `tmux kill-server`)
    ulimit -r                          # should print 99
    ```

2. Install pixi (installs to `~/.pixi`, no sudo)

    ```
    # On the Franka PC (ssh franka-pc, user franka)
    curl -fsSL https://pixi.sh/install.sh | sh
    exec $SHELL   # reload the shell so pixi is on PATH
    ```

3. Add a deploy key

    To pull/push the repo without logging in to GitHub, an SSH deploy key with write access was added
    to the repo (Settings → Deploy keys, *Franka-PC Deploy Key*). The key is `~/.ssh/franka_server_deploy`,
    used through the host alias `github-franka-server` in `~/.ssh/config`:

    ```
    Host github-franka-server
        HostName github.com
        User git
        IdentityFile ~/.ssh/franka_server_deploy
        IdentitiesOnly yes
    ```

    !!! warning "Commit with your own name"

        `franka` is a shared account. The user defaults to "franka-pc". Please add your name in the commit message. 

4. Clone the repo

    ```
    cd ~
    git clone --recurse-submodules git@github-franka-server:Applied-Dynamics-Lab/franka-server.git
    ```

5. Build the server

    ```
    # first run downloads the environment, ~10 min
    cd ~/franka-server
    pixi run build
    ```

6. Launch

    ```
    pixi run launch-fake   # optional check with mock hardware first
    pixi run launch        # real robot at $FR3_IP (10.69.54.223), ROS_DOMAIN_ID=1
    ```


<!-- TODO: #49 [docs] Instructions to install zsh fonts when ssh on the server -->

## How the build works
There are three layers, each with its own file in the
[franka-server repo](https://github.com/Applied-Dynamics-Lab/franka-server):

| Layer | Defined in | Installed to | Contents |
|-------|------------|--------------|----------|
| 1. Binary packages (conda) | `pixi.toml`, `pixi.lock` | `.pixi/envs/default/` | ROS 2 Humble, ros2_control, pinocchio, ruckig, Eigen, Poco, compilers, cmake, colcon, vcstool |
| 2. Source dependencies | `deps.repos`, `.gitmodules` | `deps/`, `crisp_controllers/` | libfranka 0.18.1, franka_ros2 v2.1.0, franka_description 1.0.2, `arm_interfaces` (from this repo, franka-client, pinned commit), crisp_controllers v2.4.1 |
| 3. Server packages | `*/package.xml`, `colcon_defaults.yaml` | `build/`, `install/` | `franka_server`, `fr3_controllers`, and the layer 2 packages |

`pixi run build` does all three.

**1. Binary packages.** pixi installs conda packages from two channels: `robostack-humble`
(ROS 2 Humble built as conda packages by [RoboStack](https://robostack.github.io)) and
`conda-forge` (everything else). `pixi.toml` lists what we need; `pixi.lock` records the exact
version of every package, so every machine gets the same environment. Any `pixi run ...` or
`pixi shell` first checks that `.pixi/` matches the lock file and installs what's missing.
The environment does not touch the system: deleting `.pixi/` removes it entirely.

**2. Source dependencies.** Some packages are not available (or not in the right version) as
conda packages, so they are built from source:

- *libfranka 0.18.1*: has to match the robot's system version
  ([compatibility table](https://frankarobotics.github.io/docs/compatibility.html)). The conda-forge
  0.18 builds link against a urdfdom version that RoboStack doesn't ship, so they fail to load.
- *franka_ros2 v2.1.0*: RoboStack only has 1.0.0.
- *franka_description 1.0.2*: same version as the previous setup.
- *arm_interfaces*: the messages shared with the clients (`CartesianTrajectory`, used by `fr3_pose_controller`).
  They live in franka-client; the server clones franka-client at a pinned commit and builds only `arm_interfaces`
  from it, so both sides use the same message definitions. After changing the message, bump that commit in
  `deps.repos`.

`pixi run deps` clones the repositories listed in `deps.repos` into `deps/` with
[vcstool](https://github.com/dirk-thomas/vcstool), and checks out the `crisp_controllers` git
submodule at the commit recorded in the repo. It only clones what is missing (`--skip-existing`): it
never updates or overwrites a repository already in `deps/`.

!!! warning "Submodule reset"

    `pixi run build` runs `git submodule update`, which resets `crisp_controllers/` to the commit recorded
    in the repo. To try another crisp version, check it out **and** `git add crisp_controllers` before building.

**3. colcon build.** `pixi run build` runs `colcon build --packages-up-to franka_server`. colcon
reads its options from `colcon_defaults.yaml` (pointed to by `COLCON_DEFAULTS_FILE`, set in
`pixi.toml`):

- source folders: `franka_server`, `fr3_controllers`, `crisp_controllers`, `deps`
- `--symlink-install`: Python files, launch files and configs are linked, not copied, so editing
  them needs no rebuild
- CMake flags: Release, Ninja, tests off, libfranka examples on

`--packages-up-to franka_server` builds `franka_server` and everything it depends on, following
the `<depend>` / `<exec_depend>` tags of the `package.xml` files. So a package needed at runtime
must be listed in `franka_server/package.xml`, otherwise it is not built. Packages in `deps/` that
nothing depends on (e.g. the Gazebo or MoveIt packages of franka_ros2) are skipped.

**Activation.** Inside `pixi run` / `pixi shell`, RoboStack sets up the ROS 2 underlay (the
equivalent of `source /opt/ros/humble/setup.bash`), then `scripts/pixi_activate.sh` sources
`install/local_setup.sh` (our overlay) and sets the `FR3_IP` (`10.69.54.223`) and `ROS_DOMAIN_ID` (`1`)
defaults. Both can be overridden from the shell, e.g. `ROS_DOMAIN_ID=5 pixi run launch`.
There's nothing to add to `~/.bashrc`.

### Common changes

- **Add a ROS / conda package**: `pixi add ros-humble-<name>` (ROS packages use dashes:
  `foxglove_bridge` → `ros-humble-foxglove-bridge`). Commit `pixi.toml` and `pixi.lock`.
  Search with `pixi search 'ros-humble-*foo*'`.
- **Add a source dependency**: add it to `deps.repos`, add a `<depend>` or `<exec_depend>` on its
  package in the `package.xml` that uses it, then `pixi run build`.
- **Change a source dependency version** (e.g. libfranka): edit `version:` in `deps.repos`, then
  delete the old clone and its build so they are fetched and rebuilt:
  `rm -rf deps/libfranka build/libfranka install/libfranka && pixi run build`.
  For `arm_interfaces`, the repo is `franka-client`:
  `rm -rf deps/franka-client build/arm_interfaces install/arm_interfaces && pixi run build`.
- **Update the conda packages**: `pixi update` (updates `pixi.lock`; test before committing).
- **Start from scratch**: `rm -rf .pixi deps && pixi run clean && pixi run build`.

!!! danger "Don't rebuild while the server is running"

    The build replaces the controller libraries in `install/` that the running server has loaded.
    Stop the server before `pixi run build`.

### Pinned versions

A few packages in `pixi.toml` are pinned because newer versions break, or may break, the build:

- `setuptools < 80`: newer versions break `colcon build --symlink-install` for Python packages.
- `empy 3.*`: ROS message generation (rosidl) doesn't work with empy 4.
- `cmake 3.*`: precaution, CMake 4 refuses packages declaring `cmake_minimum_required` below 3.5.

## Testing `libfranka`
libfranka is the low level C++ API to send commands to the robot. Its examples are built with the server,
in `~/franka-server/build/libfranka/examples/`, and run with `pixi run example <name>` (against `$FR3_IP`).

Before running them: stop the server (only one client can be connected to the robot at a time), unlock
the joints and activate FCI in Desk.

```
cd ~/franka-server
pixi run example echo_robot_state      # read-only: tests the connection and libfranka/robot compatibility
pixi run example print_joint_poses     # read-only
pixi run example communication_test    # MOVES the robot home: checks the 1 kHz loop (lost packets)
pixi run example grasp_object "1 0.04" # gripper: <homing 0/1> <object width [m]>
```

!!! warning "Motion examples"

    Most examples first move the robot to a start pose. Keep the external activation device (e-stop) at hand.

Other examples are available. You can take a look with
```
ls build/libfranka/examples
```
