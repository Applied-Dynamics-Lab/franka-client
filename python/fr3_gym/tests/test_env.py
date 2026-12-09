import numpy as np
import pytest
from fakes import R_DOWN, FakeRobot, FakeTime, transform
from fr3_gym import EpisodeAborted, FR3Env, SafetyLimits
from fr3_gym.state import DEFAULT_TIP_IN_FLANGE
from fr3_gym.tasks import ReachConfig, ReachTask
from scipy.spatial.transform import Rotation


class Log:
    def __init__(self):
        self.samples = []

    def log(self, stream, values):
        self.samples.append((stream, values))

    def stream(self, name):
        return [v for s, v in self.samples if s == name]


def make_env(**kw):
    ft = FakeTime()
    robot = FakeRobot(ft, F_T_EE=kw.pop("F_T_EE", None))
    task = kw.pop("task", None) or ReachTask(ReachConfig(dwell=0.1, move_time=0.2))
    env = FR3Env(robot, task, now=ft.now, sleep=ft.sleep, pose_factory=lambda p, o: (p, o), **kw)
    return env, robot, ft


def run(env):
    obs, info = env.reset()
    n = 0
    while True:
        obs, reward, terminated, truncated, info = env.step(np.zeros(0))
        n += 1
        if terminated or truncated:
            return n, terminated, truncated, info


def test_reach_episode_follows_programme_with_hand_tcp_controller():
    hand = transform(Rotation.from_euler("z", -np.pi / 4).as_matrix(), (0, 0, 0.1034))
    log = Log()
    env, robot, ft = make_env(F_T_EE=hand, recording=log)
    start_flange = robot.T_flange.copy()
    n, terminated, truncated, info = run(env)

    assert truncated and not terminated
    assert n == round(env.task.episode_time * env.task.rate)
    assert robot.switches == ["osc_controller"] and len(robot.moves) == 1
    # the fake tracks perfectly, so the fingertip followed the programme and came back
    expected_start = start_flange[:3, :3] @ np.asarray(DEFAULT_TIP_IN_FLANGE) + start_flange[:3, 3]
    np.testing.assert_allclose(info["fingertip"], expected_start, atol=1e-9)
    # orientation held: flange still pointing down, hand at -45 deg about it
    np.testing.assert_allclose(robot.T_flange[:3, :3], R_DOWN, atol=1e-9)
    obs, sent = log.stream("obs"), log.stream("action")
    assert len(obs) == len(sent) == n  # one sample each per step, as contact_lab's run_episode
    peak = max(np.linalg.norm(o["fingertip"] - expected_start) for o in obs)
    assert peak == pytest.approx(env.task.config.move_size, rel=1e-6)
    phases = [a["phase"] for a in sent]
    assert phases[0] == 0 and phases == sorted(phases) and phases[-1] == len(env.task.segments) - 1
    # perfect tracking: each obs is the fingertip at the target sent just before
    np.testing.assert_allclose(obs[5]["fingertip"], sent[5]["target"], atol=1e-9)
    assert robot.streaming  # left on until close
    env.close()
    assert not robot.streaming


def test_server_side_ee_offset_sends_fingertip_itself():
    env, robot, ft = make_env(controller_point_in_flange=DEFAULT_TIP_IN_FLANGE)
    env.reset()
    sent, _ = robot.published[-1]
    np.testing.assert_allclose(sent, env.snapshot.fingertip, atol=1e-12)


def test_force_aborts_and_holds():
    log = Log()
    env, robot, ft = make_env(recording=log, limits=SafetyLimits(max_force=20.0))
    env.reset()
    env.step(np.zeros(0))
    robot.contact_force = np.array([0.0, 25.0, 0.0])
    obs, r, terminated, truncated, info = env.step(np.zeros(0))
    assert terminated and "force" in info["abort"]
    sent, _ = robot.published[-1]
    np.testing.assert_allclose(env.target, env.snapshot.fingertip)  # holds where it is
    assert [e["label"] for e in log.stream("event")] == ["reset", "abort"]
    with pytest.raises(EpisodeAborted):
        env.step(np.zeros(0))


def test_stale_state_aborts():
    env, robot, ft = make_env()
    env.reset()
    robot.state_delay = 0.1
    *_, terminated, truncated, info = env.step(np.zeros(0))
    assert terminated and "old" in info["abort"]


def test_dry_run_commands_nothing():
    env, robot, ft = make_env(dry_run=True)
    n, terminated, truncated, info = run(env)
    assert truncated
    assert robot.published == [] and robot.moves == [] and robot.switches == []
    assert not robot.streaming
