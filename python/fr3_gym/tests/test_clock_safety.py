import numpy as np
import pytest
from fakes import R_DOWN, FakeTime, state_msg, transform
from fr3_gym import FixedRateClock, SafetyLimits, SafetyMonitor, snapshot_from_state


def test_clock_keeps_absolute_schedule():
    ft = FakeTime(0.0)
    clock = FixedRateClock(0.02, now=ft.now, sleep=ft.sleep)
    clock.start()
    for k in range(1, 6):
        ft.t += 0.005  # work
        assert clock.wait() == 0.0
        assert ft.t == pytest.approx(0.02 * k)


def test_clock_reports_lateness_and_skips_missed_ticks():
    ft = FakeTime(0.0)
    clock = FixedRateClock(0.02, now=ft.now, sleep=ft.sleep)
    clock.start()
    ft.t = 0.025  # 5 ms late for the first tick
    assert clock.wait() == pytest.approx(0.005)
    assert ft.t == pytest.approx(0.025)  # no sleep
    ft.t = 0.1  # 60 ms late for the tick at 0.04: missed
    assert clock.wait() == pytest.approx(0.06)
    assert clock.missed == 3
    clock.wait()
    assert ft.t == pytest.approx(0.12)


def _snapshot(force=(0, 0, 0), mode=2, received=0.0):
    return snapshot_from_state(state_msg(transform(R_DOWN, (0.45, 0, 0.5)), force=force, robot_mode=mode), received)


def test_safety_target_checks():
    m = SafetyMonitor(SafetyLimits())
    tip = np.array([0.45, 0.0, 0.35])
    assert m.check_target(tip + [0.01, 0, 0], tip) is None
    assert "workspace" in m.check_target([1.0, 0.0, 0.35], [1.0, 0.0, 0.35])
    assert "from the fingertip" in m.check_target(tip + [0.1, 0, 0], tip)
    assert "invalid" in m.check_target([np.nan, 0, 0], tip)


def test_safety_state_checks():
    m = SafetyMonitor(SafetyLimits(max_force=25.0, max_state_age=0.02))
    assert m.check_state(_snapshot(), now=0.01) is None
    assert "force" in m.check_state(_snapshot(force=(0, 0, -30)), now=0.0)
    assert "reflex" in m.check_state(_snapshot(mode=4), now=0.0)
    assert "old" in m.check_state(_snapshot(), now=0.05)
    assert m.check_timing(0.03, 0.02) is None
    assert "late" in m.check_timing(0.05, 0.02)
