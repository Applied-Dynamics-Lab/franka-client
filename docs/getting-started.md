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
    # pwd: franka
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
        # pwd: FrankaPC2024
        ``` 

        <!-- TODO: #49 [docs] Instructions to install zsh fonts when ssh -->

    ??? tip "SSH without the password"
        TODO...
        <!-- # TODO: #48 Add ssh withouth password instructions -->


## 2. Start the Robot
<!-- TODO: Add Desk images -->

1. Power on the *Franka Controller*

2. Open *Franka Desk*
	- You have two options: on the **Franka PC** or via **SSH** (recommended)

    - **On the *Franka PC***
        - Open a session using the monitor connected to the PC
            - User: csirois, pwd: FrankaPC2024
            - User: franka, pwd: franka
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

1. Unlock the joints
<!-- TODO: #46 Add picture -->

1. Activate FCI

admin
frankaadmin

## 3. Test the robot
See [Franka Server User Guide](./franka-server.md) for a comprehensive guides on the **Franka Server** 
functionalities.

1. TODO: Add test script

```bash
# On the server
fr3-launch
```

!!! tip "Save the motors"

    Make sure to lock the joints when you don't plan to use the robot for a few minutes. It prevents the motors 
    from overheating.

## 4. Setup the client
franka-client provides the `arm_client` Python API and the `fr3` command to control the FR3 from your
workstation (Linux). They talk to the server over ROS 2, but you do not need to know ROS to use them.

Follow the steps to install the project:

1. On your host, clone the project
    ```bash
    git clone https://github.com/Applied-Dynamics-Lab/franka-client.git
    ```

2. Install the environment
    ```bash
    cd franka-client
    pixi install # (1)!
    pixi run setup-colcon 
    ```
    1. See the note below for pixi installation


3. Build the ROS2 packages
    ```bash
    pixi run -e humble build
    ```

    !!! info "ROS2 Workspace"
    
        This builds the ROS2 packages to `install_humble` and `build_humble`.

4. Verify the installation (no robot needed)
    ```bash
    pixi run -e humble test-install
    pixi run -e humble fr3 fk 0 -45 0 -135 0 90 45 --deg   # forward kinematics of the home pose
    ```

!!! note "Pixi"

    [Pixi](https://pixi.prefix.dev/latest/) is a fast package management tool. 
    To install, follow the [installation instructions](https://pixi.prefix.dev/latest/installation/).

!!! tip "No need to source the workspace"

    The pixi environment automatically sources `install_humble/setup.sh` (see `scripts/activate_overlay.sh`),
    so the built packages are available in any `pixi run -e humble ...` command or `pixi shell -e humble` session,
    whether you use bash or zsh. You don't need to `source install_humble/setup.bash` yourself.

    The workspace is sourced when the environment starts. If a build adds a **new** package, start a new
    `pixi shell` (or `pixi run` command) to pick it up. Rebuilding existing packages needs no extra step.

!!! info "Environments"

    | Environment | For | Access |
    |---|---|---|
    | `humble` | the client: `fr3`, `arm_client`, recording, browser teleoperation, examples | public |
    | `haptic` | `humble` + haptic teleoperation with the Inverse3 (`fr3_teleop`, `python/fr3_haptic`) | needs read access to the private [adl-python](https://github.com/Applied-Dynamics-Lab/adl-python) repo, with an SSH key on GitHub |
    | `analysis` | the rim-delays figures, on any laptop (no ROS) | public |

    Without access to adl-python, everything but `haptic` installs and works: you do not need the
    `external/adl-python` submodule (`git clone` does not fetch it).

!!! info "Camera (RealSense D435) on WSL2"

    1. Use a USB 3 cable and port (USB-C to C works). Over USB 2 the camera enumerates but sends no frames.
    2. In Windows (admin PowerShell), once: `usbipd bind --busid <id>`; then each time:
       `usbipd attach --wsl --busid <id>` (`usbipd list` shows the id). Check in WSL: `lsusb -t` shows `5000M`.
    3. A custom WSL kernel needs USB/IP, USB video (UVC) and HID **built in** (`=y`), not as modules.
    4. Add yourself to the `video` group (`sudo usermod -aG video $USER`, then `wsl --shutdown`):
       without it the color sensor is missing.
    5. Check: `pixi run -e humble fr3 camera` (frames, rate, latency), then `fr3 calibrate intrinsics`
       (print `fr3 calibrate intrinsics --print-board board.png` at 100 %) and `fr3 camera --detect`.


## 5. Control the robot!
1. Start the server
    ```bash
    # On the Franka PC
    fr3-launch
    ```

2. Check the connection
    ```bash
    # On your workstation
    pixi run -e humble fr3 status
    ```

3. Home the robot, then run an example
    ```bash
    pixi run -e humble fr3 home
    pixi run -e humble python examples/11_joints_and_kinematics.py
    ```

The [Franka Client](franka-client/arm-client.md) page lists the terminal commands and the Python API
(moving, kinematics, recording an experiment, browser teleoperation).

If you wish to to run scripts from Visual Studio Code, look at [VS Code Setup Instructions](). 


Explore the other [`examples`](https://github.com/Applied-Dynamics-Lab/franka-client/tree/main/examples):
its README lists them by task.

To run your own experiment, see
[Your own experiment](franka-client/your-experiment.md).


## Next Steps

- Explore the [API Reference](..) for detailed documentation
- Review the [Developer Guide](../developer-guide/contributing.md) if you want to contribute
