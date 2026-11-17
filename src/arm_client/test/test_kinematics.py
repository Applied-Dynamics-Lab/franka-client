"""FR3 kinematics and the Robot methods built on it (no robot needed)."""

from unittest.mock import MagicMock

import numpy as np
import pytest
from arm_client.planning.kinematics import FR3Kinematics
from arm_client.robot import Pose, Robot
from arm_client.robot_config import FR3Config
from scipy.spatial.transform import Rotation

HOME_Q = np.array(FR3Config().home_config, dtype=float)


@pytest.fixture(scope="module")
def kin():
    return FR3Kinematics()


def test_fk_at_home_is_in_front_of_the_base_pointing_down(kin):
    position, orientation = kin.fk(HOME_Q)
    assert position[0] == pytest.approx(0.307, abs=0.01)
    assert position[1] == pytest.approx(0.0, abs=1e-6)
    assert position[2] == pytest.approx(0.487, abs=0.01)
    np.testing.assert_allclose(orientation.apply([0, 0, 1]), [0, 0, -1], atol=1e-6)  # tool z down


def test_ik_recovers_a_reachable_pose(kin):
    position, orientation = kin.fk(HOME_Q)
    target = position + np.array([0.10, 0.05, -0.10])

    solution = kin.ik(target, orientation, HOME_Q)

    assert solution.success
    assert solution.position_error < 1e-3
    assert solution.rotation_error < 1e-2
    reached, reached_orientation = kin.fk(solution.q)
    np.testing.assert_allclose(reached, target, atol=1e-3)
    assert (orientation * reached_orientation.inv()).magnitude() < 1e-2
    assert kin.within_limits(solution.q)


def test_ik_stays_close_to_the_seed(kin):
    position, orientation = kin.fk(HOME_Q)
    solution = kin.ik(position, orientation, HOME_Q)
    np.testing.assert_allclose(solution.q, HOME_Q, atol=1e-2)


def test_ik_reports_an_unreachable_pose(kin):
    _, orientation = kin.fk(HOME_Q)
    solution = kin.ik([2.0, 0.0, 0.5], orientation, HOME_Q)  # 2 m away: out of reach
    assert not solution.success
    assert solution.position_error > 0.5


def test_limit_violations_name_the_joint(kin):
    assert kin.within_limits(HOME_Q)
    q = HOME_Q.copy()
    q[3] = 0.5  # joint 4 must stay negative
    (violation,) = kin.limit_violations(q)
    assert violation.startswith("fr3_joint4 = 0.500 rad")
    assert not kin.within_limits(q)


def test_wrong_sizes_are_rejected(kin):
    with pytest.raises(ValueError, match="7 joint positions"):
        kin.fk(np.zeros(6))
    with pytest.raises(ValueError, match=r"position \[x, y, z\]"):
        kin.ik(np.zeros(2), Rotation.identity(), HOME_Q)


# --- Robot.fk / ik / move_to_joints ---


@pytest.fixture
def robot(kin):
    r = Robot.__new__(Robot)
    r.config = FR3Config()
    r._kinematics = kin
    r._current_joint = None
    r._q_current = HOME_Q.copy()
    r._target_pose = None
    r._q_target = None
    position, orientation = kin.fk(HOME_Q)
    r._current_pose = Pose(position, orientation)
    r.controller_switcher_client = MagicMock()
    r.joint_trajectory_controller_client = MagicMock()
    r.wait_until_ready = MagicMock()
    return r


def sent_goal(robot):
    (call,) = robot.joint_trajectory_controller_client.send_joint_config.call_args_list
    names, q, duration = call.args
    return names, np.array(q), duration, call.kwargs


def test_robot_fk_defaults_to_the_current_joints(robot):
    np.testing.assert_allclose(robot.fk().position, robot.end_effector_pose.position, atol=1e-9)
    assert isinstance(robot.fk(HOME_Q), Pose)


def test_robot_ik_position_keeps_the_current_orientation(robot):
    target = robot.end_effector_pose.position + np.array([0.05, 0.0, 0.0])
    q = robot.ik(position=target)
    reached = robot.fk(q)
    np.testing.assert_allclose(reached.position, target, atol=1e-3)
    assert (reached.orientation * robot.end_effector_pose.orientation.inv()).magnitude() < 1e-2


def test_robot_ik_raises_when_unreachable(robot):
    with pytest.raises(RuntimeError, match="No joint positions reach"):
        robot.ik(position=[2.0, 0.0, 0.5])
    with pytest.raises(ValueError, match="Either position or pose"):
        robot.ik()


def test_move_to_joints_switches_controller_and_derives_the_duration(robot):
    target = HOME_Q.copy()
    target[0] += 0.9  # the joint that travels the most: 0.9 rad at 0.3 rad/s

    robot.move_to_joints(target)

    robot.controller_switcher_client.switch_controller.assert_called_once_with("joint_trajectory_controller")
    names, q, duration, kwargs = sent_goal(robot)
    assert names == robot.config.joint_names
    np.testing.assert_allclose(q, target)
    assert duration == pytest.approx(3.0)
    assert kwargs == {"blocking": True}
    robot.wait_until_ready.assert_called_once()


def test_move_to_joints_never_shorter_than_the_minimum(robot):
    target = HOME_Q.copy()
    target[0] += 0.01
    robot.move_to_joints(target)
    assert sent_goal(robot)[2] == Robot.MOVE_TO_JOINTS_MIN_DURATION


def test_move_to_joints_refuses_bad_targets_before_touching_the_robot(robot):
    outside = HOME_Q.copy()
    outside[3] = 0.5
    with pytest.raises(ValueError, match="outside the joint limits: fr3_joint4"):
        robot.move_to_joints(outside)
    with pytest.raises(ValueError, match="7 joint positions"):
        robot.move_to_joints(np.zeros(6))
    with pytest.raises(ValueError, match="finite"):
        robot.move_to_joints([0, 0, 0, np.nan, 0, 1, 0])
    with pytest.raises(ValueError, match="duration must be > 0"):
        robot.move_to_joints(HOME_Q, duration=0.0)

    robot.controller_switcher_client.switch_controller.assert_not_called()
    robot.joint_trajectory_controller_client.send_joint_config.assert_not_called()


def test_home_goes_to_the_home_joints_in_the_configured_time(robot):
    robot.home()
    _, q, duration, _ = sent_goal(robot)
    np.testing.assert_allclose(q, HOME_Q)
    assert duration == robot.config.time_to_home
