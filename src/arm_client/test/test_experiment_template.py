"""experiments/_template: run.py and analyze.py end to end, with a stand-in robot (no robot needed).

The stand-in publishes real PoseStamped / WrenchStamped messages and records them with a real
`Recording`, so analyze.py reads the same columns as on the robot.
"""

import importlib.util
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import rclpy
from arm_client.recording import RecordedTopic, Recording
from arm_client.robot import Pose
from geometry_msgs.msg import PoseStamped, WrenchStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation

TEMPLATE = next(
    p / "experiments" / "_template" for p in Path(__file__).resolve().parents if (p / "experiments" / "_template").is_dir()
)


@pytest.fixture
def node():
    rclpy.init()
    n = rclpy.create_node("test_experiment_template")
    executor = SingleThreadedExecutor()
    executor.add_node(n)
    stop = threading.Event()

    def spin():
        while not stop.is_set():
            executor.spin_once(timeout_sec=0.01)

    thread = threading.Thread(target=spin, daemon=True)
    thread.start()
    yield n
    stop.set()
    thread.join(timeout=1.0)
    n.destroy_node()
    rclpy.shutdown()


class FakeRobot:
    """What run.py uses of `Robot`, publishing the end-effector pose and wrench as it 'moves'."""

    def __init__(self, node) -> None:
        self.node = node
        self.position = np.array([0.3, 0.0, 0.5])
        self.pose_pub = node.create_publisher(PoseStamped, "/tmpl/ee_pose", qos_profile_sensor_data)
        self.wrench_pub = node.create_publisher(WrenchStamped, "/tmpl/ee_wrench", qos_profile_sensor_data)
        self.homed = 0
        self.shut_down = False

    def wait_until_ready(self) -> None:
        pass

    def home(self) -> None:
        self.homed += 1

    def shutdown(self) -> None:
        self.shut_down = True

    @property
    def end_effector_pose(self) -> Pose:
        return Pose(self.position.copy(), Rotation.identity())

    def record(self, name, output_dir, notes, metadata):
        topics = [
            RecordedTopic("/tmpl/ee_pose", PoseStamped, "ee_pose"),
            RecordedTopic("/tmpl/ee_wrench", WrenchStamped, "ee_wrench"),
        ]
        run = Recording(self.node, topics, name=name, output_dir=output_dir, rate_hz=None, notes=notes, metadata=metadata)
        self._run = run
        return run

    def move_to(self, position, speed) -> None:
        deadline = time.monotonic() + 2.0
        while self.pose_pub.get_subscription_count() == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        start = self.position.copy()
        for s in np.linspace(0.0, 1.0, 11):
            self.position = start + s * (np.asarray(position) - start)
            pose = PoseStamped()
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = self.position
            self.pose_pub.publish(pose)
            wrench = WrenchStamped()
            wrench.wrench.force.z = -2.0
            self.wrench_pub.publish(wrench)
            time.sleep(0.005)
        time.sleep(0.05)  # let the last messages arrive


def load_template_module(name: str):
    sys.path.insert(0, str(TEMPLATE))
    try:
        spec = importlib.util.spec_from_file_location(f"template_{name}", TEMPLATE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(TEMPLATE))


def test_template_runs_every_condition_and_analyzes_the_session(node, tmp_path, monkeypatch, capsys):
    run_py = load_template_module("run")
    analyze = load_template_module("analyze")
    robot = FakeRobot(node)
    monkeypatch.setattr(run_py, "Robot", lambda namespace: robot)
    monkeypatch.setattr(run_py, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(run_py, "CONDITIONS", ["x", "z"])

    run_py.main()

    assert robot.homed == 2 and robot.shut_down
    (session_file,) = (tmp_path / "data").glob("session_template_*.json")
    session = json.loads(session_file.read_text())
    runs = analyze.load_session(session_file)
    assert [r.name.split("_")[1] for r in runs] == ["x", "z"]
    assert all((r / "samples.mcap").exists() for r in runs)
    assert json.loads((runs[0] / "metadata.json").read_text())["condition"] == "x"

    summary = analyze.summarize(runs[0])
    assert summary["path_mm"] == pytest.approx(2 * run_py.DISTANCE * 1e3, rel=0.05)  # out and back
    assert summary["peak_force_N"] == pytest.approx(2.0)
    assert session["name"] == "template"

    analyze.main([str(session_file)])
    out = capsys.readouterr().out
    assert "path_mm" in out and runs[1].name in out
