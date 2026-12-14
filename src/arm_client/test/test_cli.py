"""The ``fr3`` command line, with a stand-in robot (no robot needed)."""

from unittest.mock import MagicMock

import numpy as np
import pytest
from arm_client.robot import Pose
from arm_client.robot_config import FR3Config
from scipy.spatial.transform import Rotation

from arm_client import cli

HOME_Q = np.array(FR3Config().home_config, dtype=float)
DOWN = Rotation.from_euler("xyz", [180, 0, 0], degrees=True)


class FakeRobot:
    def __init__(self) -> None:
        self.config = FR3Config()
        self.q = HOME_Q.copy()
        self.end_effector_pose = Pose(np.array([0.307, 0.0, 0.487]), DOWN)
        self.end_effector_external_wrench = {"force": np.array([0.1, 0.2, -9.8]), "torque": np.zeros(3)}
        self.controller_switcher_client = MagicMock()
        self.controller_switcher_client.get_active_controller.return_value = "fr3_pose_controller"
        self.calls: list[tuple] = []
        self.ik_raises: Exception | None = None
        self.shut_down = False

    def is_homed(self) -> bool:
        return True

    def home(self, time_to_home=None):
        self.calls.append(("home", time_to_home))

    def move_to_joints(self, q, duration=None, max_joint_speed=0.3):
        self.calls.append(("move_to_joints", np.asarray(q), duration, max_joint_speed))

    def ik(self, pose):
        if self.ik_raises is not None:
            raise self.ik_raises
        return HOME_Q.copy()

    def move_to(self, pose, speed):
        self.calls.append(("move_to", pose.position.copy(), speed))

    def shutdown(self):
        self.shut_down = True


@pytest.fixture
def robot():
    return FakeRobot()


def run(robot, argv, answer=""):
    """Run ``fr3 <argv>`` against the fake robot, answering the confirmation prompt."""
    original = cli.confirm

    def confirm(message, assume_yes, read=None):
        return original(message, assume_yes, read=lambda _prompt: answer)

    cli.confirm = confirm
    try:
        return cli.main(argv, connect_fn=lambda namespace: robot)
    finally:
        cli.confirm = original


def test_status_prints_the_state(robot, capsys):
    assert run(robot, ["status"]) == 0
    out = capsys.readouterr().out
    assert "fr3_pose_controller" in out
    assert "position [0.3070, 0.0000, 0.4870] m, rpy [180.0" in out
    assert "-9.80] N" in out
    assert robot.shut_down


def test_move_joints_in_degrees_after_confirmation(robot):
    assert run(robot, ["move-joints", "0", "-45", "0", "-135", "0", "90", "45", "--deg", "--duration", "4"]) == 0
    (call,) = robot.calls
    assert call[0] == "move_to_joints"
    np.testing.assert_allclose(call[1], HOME_Q, atol=1e-12)
    assert call[2] == 4.0


def test_nothing_moves_when_the_operator_cancels(robot):
    assert run(robot, ["move-joints", *["0"] * 7], answer="n") == 1
    assert run(robot, ["home"], answer="no") == 1
    assert run(robot, ["move", "0.4", "0", "0.3"], answer="q") == 1
    assert robot.calls == []
    assert robot.shut_down


def test_yes_skips_the_prompt(robot):
    assert run(robot, ["home", "--yes", "--duration", "3"], answer="n") == 0
    assert robot.calls == [("home", 3.0)]


def test_move_keeps_the_orientation_and_uses_the_joint_controller(robot):
    assert run(robot, ["move", "0.4", "0.1", "0.3"]) == 0
    robot.controller_switcher_client.switch_controller.assert_called_once_with("joint_trajectory_controller")
    (call,) = robot.calls
    np.testing.assert_allclose(call[1], [0.4, 0.1, 0.3])
    assert call[2] == 0.05


def test_an_unreachable_pose_is_refused_before_asking(robot, capsys):
    robot.ik_raises = RuntimeError("No joint positions reach position [2. 0. 0.5] m")
    assert run(robot, ["move", "2", "0", "0.5"]) == 1
    assert robot.calls == []
    assert "No joint positions reach" in capsys.readouterr().err
    assert robot.shut_down


def test_switch_and_controllers(robot, capsys):
    controller = MagicMock()
    controller.name, controller.state = "osc_controller", "inactive"
    robot.controller_switcher_client.get_controller_list.return_value = [controller]
    assert run(robot, ["controllers"]) == 0
    assert "inactive  osc_controller" in capsys.readouterr().out
    assert run(robot, ["switch", "osc_controller"]) == 0
    robot.controller_switcher_client.switch_controller.assert_called_with("osc_controller")


def test_offline_commands_do_not_connect(capsys):
    def no_robot(namespace):
        raise AssertionError("fk/ik must not connect to the robot")

    assert cli.main(["fk", "0", "-45", "0", "-135", "0", "90", "45", "--deg"], connect_fn=no_robot) == 0
    assert "position [0.3069, -0.0000, 0.4869] m" in capsys.readouterr().out
    assert cli.main(["ik", "0.4", "0.1", "0.3"], connect_fn=no_robot) == 0
    assert cli.main(["ik", "2", "0", "0.5"], connect_fn=no_robot) == 1


def _no_robot(namespace):
    raise AssertionError("an offline command connected to the robot")


def test_calibrate_intrinsics_prints_the_board_offline(tmp_path):
    import cv2

    png = tmp_path / "board.png"
    assert cli.main(["calibrate", "intrinsics", "--print-board", str(png)], connect_fn=_no_robot) == 0
    board = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    assert board.shape == (5 * 160, 7 * 160)                       # repo detector.yaml: 7x5 squares


def test_calibrate_intrinsics_needs_the_board_sizes(tmp_path, capsys):
    cfg = tmp_path / "detector.yaml"
    cfg.write_text("stages:\n  - type: charuco\n    branch: calibration\n    squares: [7, 5]\n"
                   "    square_size: null\n    marker_size: null\n")
    assert cli.main(["calibrate", "intrinsics", "--detector", str(cfg), "--print-board", str(tmp_path / "b.png")],
                    connect_fn=_no_robot) == 1
    assert "square_size" in capsys.readouterr().err


def test_calibrate_extrinsics_needs_intrinsics_first(tmp_path, capsys):
    empty = tmp_path / "calibration.yaml"
    empty.write_text("K: null\nwidth: null\nheight: null\n")
    robot = FakeRobot()
    assert cli.main(["calibrate", "extrinsics", "--calibration", str(empty)], connect_fn=lambda ns: robot) == 1
    assert "fr3 calibrate intrinsics" in capsys.readouterr().err
    assert robot.shut_down


def test_camera_detect_refuses_a_bad_detector_config_before_opening_the_camera(tmp_path, capsys, monkeypatch):
    import arm_client.perception as perception

    monkeypatch.setattr(perception, "make_source", lambda *a, **k: pytest.fail("camera opened"))
    cfg = tmp_path / "detector.yaml"
    cfg.write_text("stages:\n  - type: marker_poses\n    marker_size: null\n")
    assert cli.main(["camera", "--detect", "--detector", str(cfg)], connect_fn=_no_robot) == 1
    assert "marker_size" in capsys.readouterr().err


def test_fresh_sample_counts_each_frame_once_across_a_timeout():
    from types import SimpleNamespace

    def sample(received):
        return SimpleNamespace(frame=SimpleNamespace(received=received))

    old, s1, s2 = sample(0.5), sample(2.0), sample(3.0)
    timeline = iter([old, s1, s1, s2, s2, s2])                      # latest frame at each call

    class FakeCamera:
        def wait_for_sample(self, timeout=1.0, newer_than=None):
            latest = next(timeline)
            return None if newer_than is not None and latest.frame is newer_than.frame else latest

    assert cli._fresh_sample(FakeCamera(), after=1.0, n=2, timeout=5.0) is s2
