"""Browser teleoperation: a real viser server, a stand-in robot (no robot needed)."""

import socket
from unittest.mock import MagicMock

import numpy as np
import pytest
import viser
from arm_client.robot import Pose
from arm_client.teleop.viser_teleop import ViserTeleop, ViserTeleopConfig
from scipy.spatial.transform import Rotation

DOWN = Rotation.from_quat([1.0, 0.0, 0.0, 0.0])  # tool z pointing down
START = Pose(np.array([0.4, 0.0, 0.4]), DOWN)


class FakeRobot:
    """What ViserTeleop uses of `Robot`: the measured pose, targets, controllers, home."""

    def __init__(self) -> None:
        self.end_effector_pose_value = START.copy()
        self.targets: list[Pose] = []
        self.controller_switcher_client = MagicMock()
        self.fr3_pose_controller_parameters_client = MagicMock()
        self.fr3_pose_controller_parameters_client.get_parameters.return_value = [
            True,
            [0.2, -0.4, 0.05],
            [0.7, 0.4, 0.7],
        ]
        self.homed = 0

    @property
    def end_effector_pose(self) -> Pose:
        return self.end_effector_pose_value.copy()

    def set_target(self, pose: Pose) -> None:
        self.targets.append(pose.copy())

    def home(self) -> None:
        self.homed += 1
        self.end_effector_pose_value = Pose(np.array([0.3, 0.0, 0.5]), DOWN)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server():
    s = viser.ViserServer(host="127.0.0.1", port=free_port(), verbose=False)
    yield s
    s.stop()


@pytest.fixture
def teleop(server):
    robot = FakeRobot()
    t = ViserTeleop(robot, ViserTeleopConfig(param_file=None), server=server)
    t._setup()  # start() without the loop thread: the tests call step()
    yield t, robot


def drag(teleop, position, wxyz=(0.0, 1.0, 0.0, 0.0)):
    teleop._gizmo.position = np.asarray(position, dtype=float)
    teleop._gizmo.wxyz = np.asarray(wxyz, dtype=float)


def test_start_switches_controller_and_reads_the_workspace(teleop):
    t, robot = teleop
    robot.controller_switcher_client.switch_controller.assert_called_once_with("fr3_pose_controller")
    np.testing.assert_allclose(t.workspace_min, [0.2, -0.4, 0.05])
    np.testing.assert_allclose(t.workspace_max, [0.7, 0.4, 0.7])
    assert len(robot.targets) == 1  # the start pose, so the robot holds where it is


def test_a_still_gizmo_sends_nothing_more(teleop):
    t, robot = teleop
    for _ in range(5):
        t.step()
    assert len(robot.targets) == 1


def test_a_moved_gizmo_sends_one_target_per_move(teleop):
    t, robot = teleop
    drag(t, [0.45, 0.0, 0.4])
    t.step()
    t.step()
    assert len(robot.targets) == 2
    np.testing.assert_allclose(robot.targets[-1].position, [0.45, 0.0, 0.4], atol=1e-6)


def test_moves_inside_the_deadband_are_ignored(teleop):
    t, robot = teleop
    drag(t, START.position + [2e-4, 0.0, 0.0])
    t.step()
    assert len(robot.targets) == 1


def test_a_rotation_sends_a_target(teleop):
    t, robot = teleop
    turned = Rotation.from_euler("z", 10, degrees=True) * DOWN
    x, y, z, w = turned.as_quat()
    drag(t, START.position, (w, x, y, z))
    t.step()
    assert len(robot.targets) == 2
    assert (robot.targets[-1].orientation * turned.inv()).magnitude() < 1e-6


def test_targets_are_clipped_into_the_workspace(teleop):
    t, robot = teleop
    drag(t, [1.5, 0.0, -0.3])
    t.step()
    np.testing.assert_allclose(robot.targets[-1].position, [0.7, 0.0, 0.05], atol=1e-6)


def test_hold_ignores_the_gizmo_until_released_then_resumes_from_the_robot(teleop):
    t, robot = teleop
    t._request("hold")
    t.step()
    assert t.holding
    n = len(robot.targets)
    drag(t, [0.5, 0.1, 0.3])
    t.step()
    assert len(robot.targets) == n  # ignored while holding

    robot.end_effector_pose_value = Pose(np.array([0.42, 0.01, 0.41]), DOWN)
    t._request("release")
    t.step()
    assert not t.holding
    np.testing.assert_allclose(t.target_position, [0.42, 0.01, 0.41], atol=1e-6)  # gizmo back on the robot


def test_home_comes_back_to_teleoperation_at_the_new_pose(teleop):
    t, robot = teleop
    t._request("home")
    t.step()
    assert robot.homed == 1
    assert robot.controller_switcher_client.switch_controller.call_count == 2  # switched back after homing
    np.testing.assert_allclose(t.target_position, [0.3, 0.0, 0.5], atol=1e-6)
    np.testing.assert_allclose(robot.targets[-1].position, [0.3, 0.0, 0.5], atol=1e-6)


def test_stop_holds_the_robot_where_it_is(teleop):
    t, robot = teleop
    robot.end_effector_pose_value = Pose(np.array([0.41, 0.0, 0.39]), DOWN)
    t.stop()
    np.testing.assert_allclose(robot.targets[-1].position, [0.41, 0.0, 0.39])


def test_rate_must_be_positive(server):
    with pytest.raises(ValueError, match="rate_hz"):
        ViserTeleop(FakeRobot(), ViserTeleopConfig(rate_hz=0), server=server)


def test_the_loop_thread_follows_the_gizmo_until_stopped(server):
    import time

    robot = FakeRobot()
    t = ViserTeleop(robot, ViserTeleopConfig(param_file=None, rate_hz=100.0), server=server)
    t.start()
    try:
        drag(t, [0.5, 0.05, 0.35])
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not np.allclose(robot.targets[-1].position, [0.5, 0.05, 0.35]):
            time.sleep(0.01)
        np.testing.assert_allclose(robot.targets[-1].position, [0.5, 0.05, 0.35], atol=1e-6)
    finally:
        t.stop()
    assert t._thread is None
    n = len(robot.targets)
    drag_after = [0.6, 0.0, 0.3]
    time.sleep(0.05)
    assert len(robot.targets) == n and not np.allclose(robot.targets[-1].position, drag_after)
