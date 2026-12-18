import gc

import numpy as np
import pytest
from fr3_gym import FR3Env
from fr3_gym.gcstats import GcMonitor
from fr3_gym.tasks import ReachTask, steps
from fr3_gym.testing import FakeRobot, FakeTime


class Log:
    def __init__(self):
        self.rows = []

    def log(self, stream, values):
        self.rows.append((stream, values))


def run(mode):
    ft = FakeTime()
    log = Log()
    env = FR3Env(FakeRobot(ft), ReachTask(segments=steps([0.002], "x", dwell=0.05)), recording=log, gc_during_episode=mode, **ft.env_kwargs())
    env.reset()
    enabled_during = gc.isenabled()
    gc.collect()  # a collection inside the episode is counted at the next step
    while True:
        *_, term, trunc, _ = env.step(np.zeros(0))
        if term or trunc:
            break
    env.close()
    return log, enabled_during


def test_gc_time_is_logged_per_step():
    log, enabled = run("on")
    assert enabled
    obs = [v for s, v in log.rows if s == "obs"]
    assert all("gc_ms" in o and "gc_gen" in o for o in obs)
    assert obs[0]["gc_gen"] == 2 and obs[0]["gc_ms"] > 0  # the gc.collect() above


def test_gc_off_during_episode_and_restored():
    assert gc.isenabled()
    _, enabled = run("off")
    assert not enabled and gc.isenabled()


def test_gc_freeze_during_episode_and_restored():
    gc.collect()
    baseline = gc.get_freeze_count()  # CPython keeps a few hundred of its own objects there
    ft = FakeTime()
    env = FR3Env(FakeRobot(ft), ReachTask(segments=steps([0.002], "x", dwell=0.05)), gc_during_episode="freeze", **ft.env_kwargs())
    env.reset()
    assert gc.get_freeze_count() > baseline + 1000 and gc.isenabled()
    env.close()
    assert gc.get_freeze_count() <= baseline and gc.isenabled()


def test_monitor_take_resets():
    m = GcMonitor.instance()
    m.take()
    gc.collect()
    ms, gen, count = m.take()
    assert gen == 2 and count >= 1 and ms >= 0
    assert m.take() == (0.0, -1, 0)


def test_bad_mode():
    ft = FakeTime()
    with pytest.raises(ValueError):
        FR3Env(FakeRobot(ft), ReachTask(), gc_during_episode="maybe", **ft.env_kwargs())
