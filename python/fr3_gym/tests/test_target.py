"""`TargetTask` and the env's force action, tare, start/retreat helpers, checks."""

import numpy as np
import pytest
from fakes import R_DOWN, FakeCamera, FakeRobot, FakeTime
from fr3_gym import EpisodeAborted, FR3Env, SafetyLimits, TargetTask
from fr3_gym.checks import check_ff
from fr3_gym.state import DEFAULT_TIP_IN_FLANGE
from test_env import Log


def make_env(task=None, camera=False, **kw):
    ft = FakeTime()
    robot = FakeRobot(ft)
    cam = None
    if camera:
        cam = FakeCamera(ft)
        cam.capture(position=(0.45, 0.10, 0.025))
    env = FR3Env(robot, task or TargetTask(), camera=cam, **ft.env_kwargs(), **kw)
    return env, robot, ft, cam


def test_force_sent_with_zero_moment_about_fingertip_and_capped():
    env, robot, ft, _ = make_env(limits=SafetyLimits(max_feedforward_force=10.0))
    obs, _ = env.reset()
    tip = obs["fingertip"]
    obs, *_ = env.step({"target": tip + [0, 0.005, 0], "force": [0.0, 5.0, 0.0]})
    force, torque = robot.wrenches[-1]
    np.testing.assert_allclose(force, [0, 5, 0])
    # hand TCP tracked, fingertip 5 cm further along the flange z (pointing down): lever (0, 0, -0.05)
    np.testing.assert_allclose(torque, np.cross([0, 0, -0.05], [0, 5, 0]), atol=1e-12)
    np.testing.assert_allclose(obs["force"], [0, 5, 0])
    np.testing.assert_allclose(obs["fingertip"], tip + [0, 0.005, 0], atol=1e-9)
    env.step(np.concatenate((obs["fingertip"], [0.0, 30.0, 0.0])))  # (6,) array form
    np.testing.assert_allclose(robot.wrenches[-1][0], [0, 10, 0])  # capped


def test_no_moment_when_controller_tracks_fingertip():
    env, robot, ft, _ = make_env(controller_point_in_flange=DEFAULT_TIP_IN_FLANGE)
    obs, _ = env.reset()
    env.step({"target": obs["fingertip"], "force": [3.0, 0.0, -2.0]})
    np.testing.assert_allclose(robot.wrenches[-1][1], 0.0, atol=1e-12)


def test_force_zeroed_at_truncation_abort_and_close():
    env, robot, ft, _ = make_env(TargetTask(episode_time=0.1))
    obs, _ = env.reset()
    for _ in range(5):
        obs, r, terminated, truncated, info = env.step({"target": obs["fingertip"], "force": [0, 4.0, 0]})
    assert truncated
    np.testing.assert_allclose(robot.feedforward_force, 0.0)

    obs, _ = env.reset()
    env.step({"target": obs["fingertip"], "force": [0, 4.0, 0]})
    robot.contact_force = np.array([0, 0, -40.0])
    *_, terminated, _, info = env.step({"target": obs["fingertip"], "force": [0, 4.0, 0]})
    assert terminated and "force" in info["abort"]
    np.testing.assert_allclose(robot.feedforward_force, 0.0)

    robot.contact_force = np.zeros(3)
    obs, _ = env.reset()
    env.step({"target": obs["fingertip"], "force": [0, 4.0, 0]})
    env.close()
    np.testing.assert_allclose(robot.feedforward_force, 0.0)
    assert not robot.streaming


def test_pose_only_task_sends_no_wrench():
    env, robot, ft, _ = make_env(TargetTask(sends_force=False))
    obs, _ = env.reset()
    env.step({"target": obs["fingertip"], "force": [0, 4.0, 0]})
    env.close()
    assert robot.wrenches == []


def test_tare_removes_bias():
    env, robot, ft, _ = make_env(limits=SafetyLimits(max_force=10.0))
    robot.wrench_bias = np.array([0.0, 0.0, -12.0, 0.1, 0.0, 0.0])  # tool weight beyond max_force
    env.move_to_start()
    tare = env.tare(0.2)
    np.testing.assert_allclose(tare[:3], R_DOWN.T @ [0, 0, -12.0], atol=1e-9)
    obs, _ = env.reset(options={"in_place": True})
    obs, *_, info = env.step({"target": obs["fingertip"]})
    assert info["abort"] is None
    np.testing.assert_allclose(obs["flange_wrench"], 0.0, atol=1e-9)
    robot.contact_force = np.array([0.0, 3.0, 0.0])
    obs, *_ = env.step({"target": obs["fingertip"]})
    np.testing.assert_allclose(obs["flange_wrench"][:3], R_DOWN.T @ [0, 3.0, 0], atol=1e-9)


def test_start_walk_episode_in_place_and_retreat():
    log = Log()
    env, robot, ft, _ = make_env(TargetTask(episode_time=1.0), recording=log)
    start = env.move_to_start()
    goal = start.fingertip + [0.0, -0.05, -0.10]
    snap = env.move_fingertip(goal, speed=0.05, settle=0.2)
    np.testing.assert_allclose(snap.fingertip, goal, atol=1e-9)
    steps = [np.linalg.norm(b[0] - a[0]) for a, b in zip(robot.published, robot.published[1:])]
    assert max(steps) <= 0.05 / 50 + 1e-9  # 5 cm/s at 50 Hz
    obs, _ = env.reset(options={"in_place": True})
    assert len(robot.moves) == 1  # no second joint move
    np.testing.assert_allclose(obs["fingertip"], goal, atol=1e-9)
    with pytest.raises(RuntimeError):
        env.move_fingertip(goal)
    env.step({"target": goal, "force": [0, 1.0, 0]}, log={"policy_obs": np.arange(4.0)})
    env.end_episode("success")
    np.testing.assert_allclose(robot.feedforward_force, 0.0)
    env.move_fingertip(goal + [0, 0, 0.1], settle=0.0)
    np.testing.assert_allclose(env.read_state().fingertip, goal + [0, 0, 0.1], atol=1e-9)
    sent = log.stream("action")
    np.testing.assert_allclose(sent[0]["policy_obs"], np.arange(4.0))
    np.testing.assert_allclose(sent[0]["force"], [0, 1.0, 0])
    assert [e["label"] for e in log.stream("event")] == ["reset", "success"]


def test_move_fingertip_stops_on_force():
    env, robot, ft, _ = make_env(limits=SafetyLimits(max_force=10.0))
    start = env.move_to_start()
    robot.contact_force = np.array([0.0, 0.0, 20.0])
    with pytest.raises(EpisodeAborted):
        env.move_fingertip(start.fingertip + [0, 0, -0.05])


def test_observation_block_terms():
    env, robot, ft, cam = make_env(TargetTask(observes_block=True), camera=True)
    obs, _ = env.reset()
    assert obs["block_visible"] == 1.0
    np.testing.assert_allclose(obs["block_pos"], [0.45, 0.10, 0.025])
    np.testing.assert_allclose(obs["block_R"], np.eye(3), atol=1e-12)
    assert obs["block_stamp"] == cam.sample.frame.stamp
    ft.t += 0.01
    cam.capture(position=(0.45, 0.09, 0.025), tilt=0.1)
    obs, *_ = env.step({"target": obs["fingertip"]})
    assert obs["block_stamp"] == cam.sample.frame.stamp  # capture time of the new frame
    assert obs["block_age"] == pytest.approx(0.02 - 0.01 + cam.latency)  # captured, then the step's tick
    assert np.arctan2(obs["block_R"][1, 2], obs["block_R"][2, 2]) == pytest.approx(obs["tilt"]) == pytest.approx(0.1)
    assert set(obs) <= set(env.observation_space.spaces)


def test_check_ff_sends_force_then_zero():
    env, robot, ft, _ = make_env()
    env.move_to_start()
    lines = []
    result = check_ff(env, force=5.0, hold=0.1, out=lines.append)
    assert any(np.allclose(f, [0, 5, 0]) for f, _ in robot.wrenches)
    np.testing.assert_allclose(robot.feedforward_force, 0.0)
    assert result.expected == pytest.approx(1e3 * 5 / (4.6 * 600))
    assert not result.sign_ok  # the fake tracks perfectly: no motion


def test_dry_run_target_task_commands_nothing():
    env, robot, ft, _ = make_env(dry_run=True)
    obs, _ = env.reset()
    env.step({"target": obs["fingertip"] + [0, 0.1, 0], "force": [0, 5, 0]})
    env.end_episode()
    env.close()
    assert robot.published == [] and robot.wrenches == [] and robot.moves == []
