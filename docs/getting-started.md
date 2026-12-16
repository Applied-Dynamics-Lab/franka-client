# Getting Started

This guide will help you get up and running with the project and basic functionalities of the Franka Arm. It assumes
the server is already installed on the mini PC. If it's not the case follow the 
[server installation instructions](franka-server/installation.md).

!!! tip "Glossary"

    - **Franka Control** / **Controller**: Black Box on the table
    - **Franka PC** / **Desktop**: Franka PC on the ground
    - **Franka Desk**: Web app to control the robot
    - **FR3-server**: Set of ros2 nodes to publish the robot states and send position commands. Running on the *Franka PC*.

!!! info "General Info"
    
    Model: Franka Research 3
    - - -
    **IPs**

    - Controller IP: 10.69.54.223
    - Franka Desktop: 10.69.54.222
    - - -
    **ROS2**

    - ROS2 Version: humble
    - Domain: 01

!!! note "Useful Resources"

    - [FR3 Documents](https://franka.de/documents)
    	- [Datasheet](https://download.franka.de/documents/Datasheet%20Franka%20Research%203_R02212_1.2_EN.pdf)
    	- [Product manual](https://download.franka.de/documents/Product%20Manual%20Franka%20Research%203_R02210_1.1_EN.pdf)
    	- [Franka hand ](https://download.franka.de/documents/Product%20Manual%20Franka%20Hand_R50010_1.1_EN.pdf)
    - [FCI Documentation](https://frankarobotics.github.io/docs/index.html)
    - [FCI API Doc (c++)](https://frankarobotics.github.io/libfranka/0.15.0/)
    - [FR3 DH Parameters](https://frankaemika.github.io/docs/control_parameters.html#denavithartenberg-parameters)
    - [FR3 Limits](https://frankaemika.github.io/docs/control_parameters.html#limits-for-franka-research-3)

## 1. Connect to the Franka PC (server)

1. Connect your host to the switch via the Ethernet cable

2. Set your network configuration

      1. **IP**: 192.168.1.3, **Net Mask**: 255.255.255.0

      2. Test the connection
        ```bash
        ping 192.168.1.2 # Ping the Franka PC
        ```
    <figure markdown="span">
    ![network_image](media/figures/network_architecture.png){ width="500" }
    <figcaption>Network Setup</figcaption>
    </figure>

3. Configure the ssh connection to the *Franka PC*

    1. Test that ssh works
    ```bash
    ssh franka@192.168.1.2
    # pwd: see sticky note on Franka PC
    ```

    2. Add ssh to your configs

        - In `~/.ssh/config` add the following configuration
  
            ```bash
            Host franka-pc
                HostName 192.168.1.2
                User franka
                IdentityFile ~/.ssh/id_ed25519  # (1)!
                ForwardX11 yes
                ForwardX11Trusted yes
                LocalForward 8443 10.69.54.223:443 # (2)!
            ```

            1. To log without the password. See comment below. 
            2. To forward desk to local port

        - You can now connect to the Franka PC with:
        ```bash
        ssh franka-pc
        # pwd: see sticky note on Franka PC
        ``` 


    ??? tip "SSH without the password"
        TODO...
        <!-- # TODO: #48 Add ssh withouth password instructions -->


## 2. Start the Robot
<!-- TODO: Add Desk images -->

1. Power on the *Franka Controller*

2. Open *Franka Desk*
	- The Desk login is `admin` / `frankaadmin`.
    
	- You have two options: on the **Franka PC** or via **SSH** (recommended)

    - **On the *Franka PC***
        - Open a session using the monitor connected to the PC
            - User: franka, pwd: see sticky note on Franka PC
        - In a browser, go to *10.69.54.223*
  
    - **Using SSH on your laptop**
        - SSH to the Franka PC
        ```
        ssh franka@192.168.1.2
        # or, if you have the ssh config
        ssh franka-pc
        ```
        - In your browser, open desk [https://localhost:8443/desk/](https://localhost:8443/desk/)
  <!-- TODO: #47 [docs] Add securit risk screenshots -->

3. Unlock the joints <!-- TODO: #46 Add picture -->


4. Activate FCI (in Desk's menu).

## 3. Start the server
The server runs on the *Franka PC*, in `~/franka-server` (a pixi environment, like the client).

```bash
ssh franka-pc
cd ~/franka-server
pixi run launch
```

The robot holds its position (`joint_trajectory_controller` is active). Keep this terminal open:
Ctrl-C stops the server. If too many packets are dropped, the server shuts down: start it again.
See the [Franka Server](franka-server/franka-server.md) guide for the other commands (RViz,
mock hardware, switching controllers by hand).

!!! tip "Save the motors"

    Lock the joints in Desk when you don't plan to use the robot for a few minutes. It prevents
    the motors from overheating.

## 4. Set up the client
franka-client provides the `arm_client` Python API and the `fr3` command to control the FR3 from your
workstation (Linux). They talk to the server over ROS 2, but you do not need to know ROS to use them.

1. Install [pixi](https://pixi.prefix.dev/latest/installation/) if you don't have it:
    ```bash
    curl -fsSL https://pixi.sh/install.sh | sh
    ```

2. Clone the project and install the environment
    ```bash
    git clone https://github.com/Applied-Dynamics-Lab/franka-client.git
    cd franka-client
    pixi install -e humble
    pixi run setup-colcon
    ```

3. Build the ROS 2 packages (to `build_humble/` and `install_humble/`)
    ```bash
    pixi run -e humble build
    ```

4. Verify the installation (no robot needed)
    ```bash
    pixi run -e humble test-install
    pixi run -e humble fr3 fk 0 -45 0 -135 0 90 45 --deg   # forward kinematics of the home pose
    ```
    The last line prints `position [0.3069, -0.0000, 0.4869] m, rpy [180.0, -0.0, 0.0] deg`.

Every command runs in the pixi environment: prefix it with `pixi run -e humble`, or open a shell
with `pixi shell -e humble` once and type the commands directly (`fr3 status`, `python ...`).

!!! tip "No need to source the workspace"

    The pixi environment sources `install_humble/setup.sh` itself (`scripts/activate_overlay.sh`),
    in bash and zsh. If a build adds a **new** package, start a new `pixi shell` (or `pixi run`
    command) to pick it up; rebuilding existing packages needs no extra step.

!!! info "Environments"

    | Environment | For | Access |
    |---|---|---|
    | `humble` | the client: `fr3`, `arm_client`, recording, browser teleoperation, examples, your experiments | public |
    | `haptic` | `humble` + haptic teleoperation with the Inverse3 (`fr3_teleop`, `fr3_plot`) | needs read access to the private [adl-python](https://github.com/Applied-Dynamics-Lab/adl-python) repo, with an SSH key on GitHub |
    | `analysis` | the rim-delays figures, on any laptop (no ROS) | public |

    Without access to adl-python, everything but `haptic` installs and works: you do not need the
    `external/adl-python` submodule (`git clone` does not fetch it). For haptics:
    `pixi install -e haptic`, then `pixi run -e haptic fr3_teleop ...`
    (see [Haptic Teleoperation](franka-client/haptic-teleop.md)).

!!! note "Updating"

    `git pull`, then `pixi run -e humble build`. Pixi updates the environment by itself when
    `pixi.lock` changed.

!!! info "Camera (RealSense D435) on WSL2"

    1. Use a USB 3 cable and port (USB-C to C works). Over USB 2 the camera enumerates but sends no frames.
    2. In Windows (admin PowerShell), once: `usbipd bind --busid <id>`; then each time:
       `usbipd attach --wsl --busid <id>` (`usbipd list` shows the id). Check in WSL: `lsusb -t` shows `5000M`.
    3. A custom WSL kernel needs USB/IP, USB video (UVC) and HID **built in** (`=y`), not as modules.
    4. Add yourself to the `video` group (`sudo usermod -aG video $USER`, then `wsl --shutdown`):
       without it the color sensor is missing.
    5. Check: `pixi run -e humble fr3 camera` (frames, rate, latency), then `fr3 calibrate intrinsics`
       and `fr3 camera --detect`. Boards and tags to print (A4, Letter): `configs/perception/targets/README.md`.

## 5. Control the robot!
With the server running (step 3), from your workstation. The commands below are a good first
session: each one checks a part of the setup.

!!! warning "Before moving the robot"

    Keep the external activation device (the stop button: press it to stop the robot) in reach,
    and clear the space around the arm. Every `fr3` command that moves the robot prints the move and waits for **Enter**;
    anything else cancels it.

1. Check the connection: active controller, joints, end-effector pose, external force
    ```bash
    pixi run -e humble fr3 status
    ```

2. Home the robot
    ```bash
    pixi run -e humble fr3 home
    ```

3. Move in joint space, then move the end effector (it keeps its orientation)
    ```bash
    pixi run -e humble fr3 move-joints 0 -30 0 -120 0 90 45 --deg
    pixi run -e humble fr3 move 0.4 0.1 0.3
    pixi run -e humble fr3 status            # the end effector is at [0.40, 0.10, 0.30]
    ```
    Targets outside the joint limits, or poses the arm cannot reach, are refused before anything
    moves.

4. Drive the robot from the browser: open [http://localhost:8080](http://localhost:8080) and drag
   the gizmo. Ctrl-C stops; the robot holds where it is.
    ```bash
    pixi run -e humble fr3 teleop
    ```

5. Record a run and look at it
    ```bash
    pixi run -e humble fr3 record --name first_run --seconds 10
    ```
    Open `data/runs/first_run/samples.mcap` in [Foxglove](https://app.foxglove.dev) (drag the file
    into the page).

Next:

- The [Franka Client](franka-client/arm-client.md) page: all the `fr3` commands and the Python
  API (moving, kinematics, recording, browser teleoperation), and VS Code.
- The [`examples`](https://github.com/Applied-Dynamics-Lab/franka-client/tree/main/examples): a
  script per task, listed in their README.
- [Your own experiment](franka-client/your-experiment.md): copy `experiments/_template/`, run it,
  analyze the runs.
- The [Developer Guide](developer-guide/contributing.md) if you want to contribute.
