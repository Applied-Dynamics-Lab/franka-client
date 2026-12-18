import numpy as np
import pytest
from fr3_gym.tasks.reach import ReachConfig, programme_target, reach_programme


def test_programme_returns_to_start():
    segments = reach_programme(ReachConfig())
    assert len(segments) == 12
    np.testing.assert_allclose(np.sum([s.offset for s in segments], axis=0), 0.0, atol=1e-15)
    start = np.array([0.4, 0.0, 0.3])
    end, index = programme_target(segments, start, 100.0)
    np.testing.assert_allclose(end, start, atol=1e-15)
    assert index == len(segments)


def test_step_then_smooth_move():
    c = ReachConfig()
    segments = reach_programme(c)
    start = np.zeros(3)
    target, index = programme_target(segments, start, 0.0)
    np.testing.assert_allclose(target, [c.step_size, 0, 0])  # a step jumps at once
    assert index == 0
    t_move = 6 * c.dwell  # first move (+x) starts after the six steps
    target, index = programme_target(segments, start, t_move + c.move_time / 2)
    assert index == 6
    np.testing.assert_allclose(target, [c.move_size / 2, 0, 0], atol=1e-12)  # min-jerk midpoint


def test_matches_contact_lab():
    """Parity with contact_lab's programme (runs only where contact_lab and Newton import)."""
    reach = pytest.importorskip("contact_lab.tasks.reach")
    sim = reach.ReachProgramme(reach.ReachConfig())
    start = np.array([0.4, 0.05, 0.3])
    sim.reset({"fingertip": start[None]})
    ours = reach_programme(ReachConfig())
    for t in np.arange(0.0, 20.0, 0.01):
        np.testing.assert_allclose(programme_target(ours, start, t)[0], sim.target(t)[0], atol=1e-12)


def test_programme_builders_return_to_start_and_roundtrip():
    from fr3_gym.tasks import ReachTask, approaches, moves, segments_from_dicts, steps

    for segments in (steps([0.002, 0.01], "xz"), moves(0.1, [0.5, 1.5], "y"), approaches(0.01, 0.01, "x")):
        assert np.allclose(np.sum([s.offset for s in segments], axis=0), 0.0)  # ends where it started
        task = ReachTask(segments=segments)
        meta = task.describe(tip_in_flange=(0, 0, 0.1534))
        assert segments_from_dicts(meta["segments"]) == segments
        assert len(meta["start_q"]) == 7 and meta["control_rate"] == 100.0
    a = approaches(0.01, 0.01, "x")
    assert [s.offset[0] for s in a] == [0.01, 0.01, -0.01, -0.01]
