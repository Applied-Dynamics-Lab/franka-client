# adl-ros2
Franka Client and ROS2 packages to perform experiments with a Franka Research 3. 

[![CI](https://github.com/McGill-Applied-Dynamics-Lab/adl-ros2/actions/workflows/ci.yml/badge.svg)](https://github.com/McGill-Applied-Dynamics-Lab/adl-ros2/actions/workflows/ci.yml)
[![Documentation](https://github.com/McGill-Applied-Dynamics-Lab/adl-ros2/actions/workflows/docs.yml/badge.svg)](https://github.com/McGill-Applied-Dynamics-Lab/adl-ros2/actions/workflows/docs.yml)

Go to [ADL ROS2 Documentation](https://mcgill-applied-dynamics-lab.github.io/adl-ros2/).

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
