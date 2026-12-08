# franka-client
Franka Client and ROS2 packages to perform experiments with a Franka Research 3. 

[![CI](https://github.com/Applied-Dynamics-Lab/franka-client/actions/workflows/ci.yml/badge.svg)](https://github.com/Applied-Dynamics-Lab/franka-client/actions/workflows/ci.yml)
[![Documentation](https://github.com/Applied-Dynamics-Lab/franka-client/actions/workflows/docs.yml/badge.svg)](https://github.com/Applied-Dynamics-Lab/franka-client/actions/workflows/docs.yml)

Go to [franka-client documentation](https://applied-dynamics-lab.github.io/franka-client/).

## Quick start

```bash
pixi install && pixi run setup-colcon
pixi run -e humble build

pixi run -e humble fr3 status       # with the server running on the Franka PC
pixi run -e humble fr3 home
pixi run -e humble fr3 --help       # move, move-joints, teleop, record, fk, ik, ...
```

```python
from arm_client.robot import Robot

robot = Robot(namespace="fr3")
robot.wait_until_ready()
with robot.record("first_run") as run:
    robot.move_to(position=[0.4, 0.0, 0.3], speed=0.05)
print(run.run_dir)
robot.shutdown()
```

See [examples/](examples/README.md) for a script per task, and the documentation for the full API.

**Your own experiment:** copy [experiments/_template/](experiments/_template/README.md) (in this repo,
or into your own repo and run it with `pixi run --manifest-path <franka-client>/pixi.toml -e humble python ...`).
See [Your own experiment](https://applied-dynamics-lab.github.io/franka-client/franka-client/your-experiment/).

Everything installs without access to the private adl-python repo, except the `haptic` environment
(haptic teleoperation with the Inverse3).
