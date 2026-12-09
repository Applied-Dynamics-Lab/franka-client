# Dev Guide

## Data Analysis
### With Foxglove
Site: https://app.foxglove.dev/mc-gill/dashboard

```download
sudo apt install ros-$ROS_DISTRO-foxglove-bridge
```

To run:
```
ros2 launch foxglove_bridge foxglove_bridge_launch.xml
```

## Teleop
Browser teleoperation: `fr3 teleop` ([client API](../franka-client/arm-client.md)).
Haptic teleoperation with the Inverse3: `fr3_teleop` ([haptic teleop](../franka-client/haptic-teleop.md)).
