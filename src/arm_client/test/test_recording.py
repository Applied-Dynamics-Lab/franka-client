"""Recording: real ROS messages in-process, written to MCAP and loaded back (no robot needed)."""

import json
import threading
import time

import numpy as np
import pytest
import rclpy
from arm_client.recording import ProcessRecording, RecordedTopic, Recording, flatten_message, free_run_name
from experiment_logger import load_streams
from geometry_msgs.msg import PoseStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

TOPICS = [
    RecordedTopic("/test_rec/joint_states", JointState, "joint_states"),
    RecordedTopic("/test_rec/ee_pose", PoseStamped, "ee_pose"),
]


@pytest.fixture
def node():
    rclpy.init()
    n = rclpy.create_node("test_recording")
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


def joint_msg(node, i: int) -> JointState:
    msg = JointState()
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.name = [f"fr3_joint{k}" for k in range(1, 8)]
    msg.position = [0.1 * i + k for k in range(7)]
    msg.velocity = [0.0] * 7
    msg.effort = [1.0] * 7
    return msg


def pose_msg(node, x: float) -> PoseStamped:
    msg = PoseStamped()
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.pose.position.x = x
    msg.pose.orientation.w = 1.0
    return msg


def wait_for(condition, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not condition():
        time.sleep(0.01)
    assert condition()


def publish(node, run, joints=20, poses=5, period=0.005):
    joint_pub = node.create_publisher(JointState, "/test_rec/joint_states", qos_profile_sensor_data)
    pose_pub = node.create_publisher(PoseStamped, "/test_rec/ee_pose", qos_profile_sensor_data)
    wait_for(lambda: joint_pub.get_subscription_count() > 0 and (poses == 0 or pose_pub.get_subscription_count() > 0))
    for i in range(joints):
        joint_pub.publish(joint_msg(node, i))
        if i < poses:
            pose_pub.publish(pose_msg(node, 0.4 + 0.01 * i))
        time.sleep(period)


def test_flatten_message_names_fields_and_skips_strings():
    cols = dict(flatten_message(pose_msg_without_node()))
    assert cols["pose.position.x"] == pytest.approx(0.5)
    assert cols["pose.orientation.w"] == pytest.approx(1.0)
    assert not any("frame_id" in k or "header" in k for k in cols)


def pose_msg_without_node() -> PoseStamped:
    msg = PoseStamped()
    msg.pose.position.x = 0.5
    msg.pose.orientation.w = 1.0
    return msg


def test_a_run_is_written_and_loads_back(node, tmp_path):
    with Recording(node, TOPICS, name="trial", output_dir=tmp_path, rate_hz=None, notes="unit test", metadata={"speed": 0.05}) as run:
        publish(node, run)
        wait_for(lambda: run.counts["joint_states"] == 20 and run.counts["ee_pose"] == 5)
        run.log("event", {"phase": 1, "label": "approach"})

    assert run.run_dir == tmp_path / "trial"
    data = load_streams(run.run_dir)
    joints, poses, events = data["joint_states"], data["ee_pose"], data["event"]
    assert len(joints) == 20 and len(poses) == 5 and len(events) == 1

    # every numeric field is a column, the header stamp is t_s, ts is the shared run clock
    np.testing.assert_allclose(joints["position_3"].to_numpy(), [0.1 * i + 3 for i in range(20)])
    assert joints["t_s"].iloc[0] > 1e9  # a ROS time stamp
    assert (np.diff(joints["ts"].to_numpy()) >= 0).all() and joints["ts"].iloc[0] >= 0
    np.testing.assert_allclose(poses["pose.position.x"].to_numpy(), [0.4 + 0.01 * i for i in range(5)])
    assert events["label"].iloc[0] == "approach"

    metadata = json.loads((run.run_dir / "metadata.json").read_text())
    assert metadata["notes"] == "unit test"
    assert metadata["speed"] == 0.05
    assert metadata["topics"] == {"joint_states": "/test_rec/joint_states", "ee_pose": "/test_rec/ee_pose"}
    assert "start_wall_time_s" in metadata


def test_rate_hz_drops_messages_before_decoding(node, tmp_path):
    with Recording(node, TOPICS[:1], output_dir=tmp_path, rate_hz=20.0, save=False) as run:
        publish(node, run, joints=40, poses=0, period=0.005)  # ~200 Hz for ~0.2 s
        time.sleep(0.1)
    assert 3 <= run.counts["joint_states"] <= 8  # ~20 Hz over ~0.25 s, not 40


def test_an_existing_run_is_never_overwritten(node, tmp_path):
    (tmp_path / "trial").mkdir()
    (tmp_path / "trial_2").mkdir()
    assert free_run_name(tmp_path, "trial") == "trial_3"
    with Recording(node, TOPICS[:1], name="trial", output_dir=tmp_path) as run:
        pass
    assert run.run_dir == tmp_path / "trial_3"


def test_misuse_is_reported(node, tmp_path):
    run = Recording(node, TOPICS, output_dir=tmp_path, save=False)
    with pytest.raises(RuntimeError, match="Start the recording"):
        run.log("event", {"x": 1})
    run.start()
    with pytest.raises(ValueError, match="recorded topic's stream"):
        run.log("joint_states", {"x": 1})
    with pytest.raises(RuntimeError, match="only be started once"):
        run.start()
    run.stop()
    with pytest.raises(ValueError, match="own stream name"):
        Recording(node, [TOPICS[0], TOPICS[0]], save=False)
    with pytest.raises(ValueError, match="rate_hz"):
        Recording(node, TOPICS, rate_hz=0, save=False)


def test_robot_record_defaults(node, tmp_path):
    from unittest.mock import MagicMock

    from arm_client.robot import Robot
    from arm_client.robot_config import FR3Config

    robot = Robot.__new__(Robot)
    robot.node = node
    robot.config = FR3Config()
    robot.controller_switcher_client = MagicMock()
    robot.controller_switcher_client.get_active_controller.return_value = "fr3_pose_controller"
    robot._q_current = np.array(robot.config.home_config, dtype=float)

    run = robot.record("trial", output_dir=tmp_path, metadata={"speed": 0.05}, save=False)
    assert [t.stream for t in run.topics] == ["joint_states", "ee_pose", "ee_wrench", "target_pose"]
    assert run.metadata["robot"]["active_controller"] == "fr3_pose_controller"
    assert run.metadata["robot"]["q0"] == pytest.approx(list(robot.config.home_config))
    assert run.metadata["speed"] == 0.05

    with_state = robot.record(robot_state=True, save=False)
    assert with_state.topics[-1].stream == "robot_state"
    assert with_state.metadata["topic_rates_hz"]["robot_state"] == 100.0  # in this process: the run's rate

    # saved runs are recorded by a separate process, which keeps every robot state
    separate = robot.record("trial", output_dir=tmp_path, robot_state=True)
    assert isinstance(separate, ProcessRecording)
    assert separate.metadata["topic_rates_hz"] == {"joint_states": 100.0, "ee_pose": 100.0, "ee_wrench": 100.0, "target_pose": 100.0, "robot_state": None}
    assert separate.metadata["robot"]["active_controller"] == "fr3_pose_controller"


def test_runs_go_to_the_data_folder_by_default(node, tmp_path, monkeypatch):
    monkeypatch.setenv("FRANKA_DATA_DIR", str(tmp_path))
    with Recording(node, TOPICS[:1], name="trial") as run:
        pass
    assert run.run_dir == tmp_path / "runs" / "trial"
    assert (run.run_dir / "metadata.json").is_file()


def test_a_separate_process_records_the_run(node, tmp_path):
    topics = [TOPICS[0], RecordedTopic("/test_rec/ee_pose", PoseStamped, "ee_pose", rate_hz=None)]
    with ProcessRecording("/", topics, name="trial", output_dir=tmp_path, rate_hz=1000.0, notes="unit test", metadata={"speed": 0.05}) as run:
        assert run.recording and run.run_dir == tmp_path / "trial"
        run.log("event", {"phase": 1, "label": "approach", "q": np.arange(3.0)})
        publish(node, run)
        time.sleep(0.3)  # the last messages reach the process
        run.log("event", {"phase": 2, "label": "done", "q": np.zeros(3)})
    assert run.counts == {"joint_states": 20, "ee_pose": 5}
    assert run.summary() == "joint_states 20, ee_pose 5"

    data = load_streams(run.run_dir)
    joints, events = data["joint_states"], data["event"]
    np.testing.assert_allclose(joints["position_3"].to_numpy(), [0.1 * i + 3 for i in range(20)])
    assert list(events["label"]) == ["approach", "done"]
    # one clock: the logged samples bracket the recorded messages
    assert events["ts"].iloc[0] <= joints["ts"].iloc[0] and joints["ts"].iloc[-1] <= events["ts"].iloc[1]

    metadata = json.loads((run.run_dir / "metadata.json").read_text())
    assert metadata["notes"] == "unit test" and metadata["speed"] == 0.05
    assert metadata["recorded_by"] == "process" and metadata["name"] == "trial"
    assert metadata["topic_rates_hz"] == {"joint_states": 1000.0, "ee_pose": None}


def test_the_process_writes_the_run_if_the_caller_goes_away(node, tmp_path):
    run = ProcessRecording("/", TOPICS[:1], name="trial", output_dir=tmp_path)
    run.start()
    run.log("event", {"label": "before the crash"})
    run._conn.close()  # as if this process died
    assert run._process.wait(timeout=20) == 0
    assert list(load_streams(tmp_path / "trial")["event"]["label"]) == ["before the crash"]


def test_a_failed_process_is_reported(node, tmp_path):
    run = ProcessRecording("/", TOPICS[:1], output_dir=tmp_path)
    run.start()
    run._process.kill()
    run._process.wait()
    with pytest.warns(UserWarning, match="no longer recorded"):
        for _ in range(100):  # the socket buffer takes a few before it fails
            run.log("event", {"x": np.zeros(20000)})
    with pytest.raises(RuntimeError, match="recording process failed"):
        run.stop()


def test_the_robot_state_is_decoded_when_read():
    import threading as _threading

    from arm_client.robot import Robot
    from arm_client.robot_config import FR3Config
    from franka_msgs.msg import FrankaRobotState
    from rclpy.serialization import serialize_message

    robot = Robot.__new__(Robot)
    robot.config = FR3Config()
    robot._franka_state_raw = None
    robot._franka_state_decoded = None
    robot._franka_state_lock = _threading.Lock()
    with pytest.raises(RuntimeError, match="No FrankaRobotState"):
        robot.franka_robot_state

    msg = FrankaRobotState()
    msg.tau_ext_hat_filtered.effort = [float(k) for k in range(7)]
    robot._callback_robot_state(serialize_message(msg))
    first, received = robot.franka_robot_state
    assert received == pytest.approx(time.monotonic(), abs=1.0)
    assert robot.franka_robot_state[0] is first  # decoded once per message
    np.testing.assert_allclose(robot.external_joint_torques, np.arange(7.0))

    msg.tau_ext_hat_filtered.effort = [1.0] * 7
    robot._callback_robot_state(serialize_message(msg))
    assert robot.franka_robot_state[0] is not first
    np.testing.assert_allclose(robot.external_joint_torques, np.ones(7))


def test_the_robot_config_sets_what_record_records(node, tmp_path):
    from unittest.mock import MagicMock

    from arm_client.recording import RecordingConfig
    from arm_client.robot import Robot
    from arm_client.robot_config import FR3Config

    robot = Robot.__new__(Robot)
    robot.node = node
    robot.config = FR3Config(recording=RecordingConfig(rate_hz=200.0, robot_state=True, robot_state_rate_hz=200.0))
    robot.controller_switcher_client = MagicMock()
    robot._q_current = None

    run = robot.record("trial", output_dir=tmp_path)
    assert isinstance(run, ProcessRecording)
    assert run.metadata["topic_rates_hz"] == {"joint_states": 200.0, "ee_pose": 200.0, "ee_wrench": 200.0, "target_pose": 200.0, "robot_state": 200.0}
    # an argument overrides the config for that run
    override = robot.record("trial", output_dir=tmp_path, rate_hz=50.0, robot_state=False, process=False)
    assert isinstance(override, Recording) and override.metadata["topic_rates_hz"] == {"joint_states": 50.0, "ee_pose": 50.0, "ee_wrench": 50.0, "target_pose": 50.0}
    # extra topics come on top of the defaults
    extra = robot.record("trial", output_dir=tmp_path, extra_topics=[RecordedTopic("/fr3/osc/friction_torque", JointState, "friction_torque")])
    assert [t.stream for t in extra.topics][-2:] == ["robot_state", "friction_torque"]
    # the defaults when the config says nothing: 100 Hz, no robot state, separate process
    assert FR3Config().recording == RecordingConfig(rate_hz=100.0, robot_state=False, robot_state_rate_hz="all", process=True)
