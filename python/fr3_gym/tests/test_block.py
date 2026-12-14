"""The camera's block in fr3_gym: held values, age, slip reference, safety, logs, raw observation."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from fakes import FakeRobot, FakeTime
from fr3_gym import BlockReader, FR3Env, SafetyLimits, SafetyMonitor, raw_observation
from fr3_gym.tasks import ReachConfig, ReachTask
from test_env import Log


class FakeCamera:
    """``latest()`` like arm_client's Camera running a BlockTracker; frames captured on demand."""

    def __init__(self, time: FakeTime, latency: float = 0.03):
        self.time = time
        self.latency = latency
        self.sample = None
        self.seq = 0

    def capture(self, visible=True, position=(0.45, 0.0, 0.325), tilt=0.0, edge_y=0.10):
        self.seq += 1
        nan = float("nan")
        result = NS(
            visible=visible,
            position=np.asarray(position, float) if visible else np.full(3, nan),
            quat=np.array([0.0, 0.0, 0.0, 1.0]) if visible else np.full(4, nan),
            tilt=tilt if visible else nan,
            edge_y=edge_y if visible else nan,
            tag_ids=(0, 1) if visible else (),
            error=0.3 if visible else nan,
        )
        frame = NS(stamp=1e9 + self.time.t - self.latency, seq=self.seq, received=self.time.t, latency=self.latency)
        self.sample = NS(result=result, frame=frame, latency=self.latency + 0.003)

    def latest(self):
        return self.sample


class BlockReach(ReachTask):
    """Reach programme whose observation includes the block (the env then requires the camera)."""

    observes_block = True

    def observe(self, snapshot, target, t):
        return raw_observation(snapshot)


def test_reader_holds_last_visible_estimate_and_ages_it():
    ft = FakeTime()
    camera = FakeCamera(ft)
    reader = BlockReader(camera, now=ft.now)
    assert reader.read() is None  # nothing yet
    camera.capture(visible=False)
    assert reader.read() is None  # never seen: still nothing
    camera.capture(tilt=0.2, edge_y=0.101)
    block = reader.read()
    assert block.visible and block.tilt == 0.2 and block.age == pytest.approx(0.03)
    assert np.isnan(block.slip)  # no reference yet
    reader.set_reference()  # from the held edge
    ft.t += 0.033
    camera.capture(visible=False)  # tags hidden: values held, age grows
    block = reader.read()
    assert not block.visible and block.tilt == 0.2 and block.frames_since_visible == 1
    assert block.age == pytest.approx(0.063) and block.slip == pytest.approx(0.0)
    ft.t += 0.033
    camera.capture(edge_y=0.104)
    block = reader.read()
    assert block.visible and block.slip == pytest.approx(0.003) and block.frames_since_visible == 0


def test_fixed_pivot_reference_and_wait_visible_timeout():
    ft = FakeTime()
    camera = FakeCamera(ft)
    reader = BlockReader(camera, pivot_y=0.10, now=ft.now)
    camera.capture(visible=False)
    with pytest.raises(TimeoutError, match="block not seen"):
        reader.wait_visible(timeout=0.1, sleep=ft.sleep)
    camera.capture(edge_y=0.112)
    assert reader.wait_visible(sleep=ft.sleep).slip == pytest.approx(0.012)
    assert reader.set_reference() == 0.10  # fixed wins


def test_check_block():
    ft = FakeTime()
    monitor = SafetyMonitor(SafetyLimits(max_block_age=0.1))
    camera = FakeCamera(ft)
    reader = BlockReader(camera, now=ft.now)
    assert "not seen" in monitor.check_block(None)
    camera.capture()
    assert monitor.check_block(reader.read()) is None
    ft.t += 0.2
    assert "ms old" in monitor.check_block(reader.read())


def make_env(task, camera=None, **kw):
    ft = FakeTime()
    robot = FakeRobot(ft)
    camera = FakeCamera(ft) if camera is True else camera
    env = FR3Env(robot, task, now=ft.now, sleep=ft.sleep, pose_factory=lambda p, o: (p, o), camera=camera, **kw)
    return env, robot, ft, camera


def test_task_observing_the_block_needs_a_camera():
    with pytest.raises(ValueError, match="observes the block"):
        make_env(BlockReach(ReachConfig(dwell=0.1, move_time=0.2)))


def test_episode_with_block_in_the_observation():
    log = Log()
    env, robot, ft, camera = make_env(BlockReach(ReachConfig(dwell=0.1, move_time=0.2)), camera=True, recording=log)
    camera.capture(edge_y=0.1005)
    obs, info = env.reset()
    # contact_lab's observe() names, the block at rest: slip 0 (its edge is the reference)
    assert set(obs) >= {"robot_q", "robot_qd", "fingertip", "flange_wrench", "block_pos", "block_quat", "tilt", "slip"}
    assert obs["slip"] == 0.0 and obs["block_quat"].tolist() == [0, 0, 0, 1]
    assert info["block_visible"] and env.block_reader.reference == 0.1005

    for k in range(10):  # camera at ~30 Hz vs 100 Hz ticks: held values in between
        if k % 3 == 0:
            camera.capture(tilt=0.01 * k, edge_y=0.1005 + 0.001 * k)
        obs, r, terminated, truncated, info = env.step(np.zeros(0))
        assert not terminated
    assert obs["tilt"] == pytest.approx(0.09) and obs["slip"] == pytest.approx(0.009)
    logged = log.stream("obs")
    assert {"block_pos", "block_quat", "tilt", "slip", "block_age", "block_visible"} <= set(logged[0])
    # last capture before step 9; read after that step's 10 ms tick: 30 ms latency + 10 ms
    assert logged[-1]["block_age"] == pytest.approx(0.04)


def test_stale_block_aborts_the_episode():
    env, robot, ft, camera = make_env(
        BlockReach(ReachConfig(dwell=0.1, move_time=0.2)), camera=True, limits=SafetyLimits(max_block_age=0.1)
    )
    camera.capture()
    env.reset()
    env.step(np.zeros(0))
    for _ in range(8):  # 80 ms of ticks with tags hidden
        camera.capture(visible=False)
        obs, r, terminated, truncated, info = env.step(np.zeros(0))
        if terminated:
            break
    assert terminated and "block estimate" in info["abort"]


def test_camera_is_only_logged_for_tasks_that_do_not_observe_it():
    log = Log()
    env, robot, ft, camera = make_env(ReachTask(ReachConfig(dwell=0.1, move_time=0.2)), camera=True,
                                      recording=log, wait_block_timeout=0.05)
    camera.capture(visible=False)
    env.reset()  # block never seen: no abort, NaN in the logs (same stream layout)
    obs, r, terminated, truncated, info = env.step(np.zeros(0))
    assert not terminated and "block_visible" not in info
    first = log.stream("obs")[0]
    assert first["block_visible"] == 0.0 and np.isnan(first["tilt"])
    camera.capture(tilt=0.3)
    env.step(np.zeros(0))
    assert log.stream("obs")[-1]["tilt"] == 0.3
