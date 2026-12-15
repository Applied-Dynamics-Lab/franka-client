# arm_client

Notes for the `arm_client` package; the root [CLAUDE.md](../../CLAUDE.md) has the controller strategy and `Robot` API patterns.

## IK and Planning

- Use PyRoki + JAX (`jax`, `jaxls`, `jaxlie`, `jax_dataclasses`) as the primary IK/planning stack.
- Preferred pattern: sequential dense IK with warm-start between waypoints and a similarity/rest cost to prevent joint flips.
- Always maintain strong pose tracking costs (position + orientation) and joint limit constraints.
- Seed each trajectory segment with the previous segment's endpoint to maintain joint continuity.
- Keep endpoint-accuracy safeguards (final-point exact IK solve).

## ROS Topics/Services

**Published:** `target_pose` (PoseStamped), `target_joint` (JointState), `target_trajectory` (CartesianTrajectory), `target_wrench` (WrenchStamped), `target_twist` (TwistStamped, feedforward), `target_accel` (AccelStamped, feedforward), `target_jog` (TwistStamped, velocity command)

**Subscribed:** `current_pose` (PoseStamped), `joint_states` (JointState), `/fr3/franka_robot_state_broadcaster/external_wrench_in_base_frame` (WrenchStamped)

**Services:** `controller_manager/{load,configure,list,switch}_controller`

**Action:** `joint_trajectory_controller/follow_joint_trajectory`
