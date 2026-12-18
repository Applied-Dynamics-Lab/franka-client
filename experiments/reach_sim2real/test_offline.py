"""The study's plumbing without a robot: an episode on fr3_gym's fake robot, recorded with
experiment_logger as `Robot.record` does, then the analysis on the run directory.

    pixi run -e humble python -m pytest experiments/reach_sim2real/test_offline.py -q
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analysis  # noqa: E402
from common import Condition, run_episode  # noqa: E402
from experiment_logger import ExperimentLogger, LoggingConfig  # noqa: E402
from fr3_gym.task import Q_READY  # noqa: E402
from fr3_gym.tasks import ReachTask, approaches, segments_from_dicts, steps  # noqa: E402
from fr3_gym.testing import FakeRobot, FakeTime  # noqa: E402


class Run:
    """`Robot.record`'s interface on an ExperimentLogger, on the fake clock."""

    def __init__(self, logger, ft):
        self.logger, self.ft, self.t0 = logger, ft, ft.now()

    def log(self, stream, values):
        self.logger.log_sample(stream, values, timestamp_s=self.ft.now() - self.t0)


def record(tmp_path, condition, name):
    ft = FakeTime()
    robot = FakeRobot(ft)
    meta = {"task": "reach", "condition": condition.name, "reach": ReachTask(segments=condition.segments, start_q=Q_READY).describe((0, 0, 0.1534))}
    with ExperimentLogger(LoggingConfig.to_file(str(tmp_path), run_name=name), metadata=meta) as logger:
        info = run_episode(robot, condition, Run(logger, ft), dry_run=False, **ft.env_kwargs())
    return tmp_path / name, info


def test_episode_recorded_and_analysed(tmp_path):
    condition = Condition("small", steps([0.002, 0.01], "x", dwell=0.3), tail=0.1)
    run_dir, info = record(tmp_path, condition, "r_small")
    assert info["abort"] is None
    meta = json.loads((run_dir / "metadata.json").read_text())
    assert segments_from_dicts(meta["reach"]["segments"]) == condition.segments
    summary = analysis.summarize(run_dir)
    assert summary["segments_done"] == 4
    run = analysis.load(run_dir)
    assert len(analysis.segments(run)) == 4  # the tail after the programme is not a segment
    assert analysis.step_fits(run) == []  # the fake robot is on target at once: nothing to fit
    holds = analysis.holds(run)
    assert all(h["err_norm_mm"] < 1.0 for h in holds)  # the fake robot tracks
    table = analysis.condition_table([run_dir, run_dir])
    assert "step +x 2 mm" in table


def test_hysteresis_on_approaches(tmp_path):
    condition = Condition("approach", approaches(0.01, 0.01, "y", travel=0.3, dwell=0.3), tail=0.1)
    run_dir, info = record(tmp_path, condition, "r_approach")
    assert info["abort"] is None
    hyst = analysis.hysteresis(analysis.load(run_dir))
    assert len(hyst) == 1 and hyst[0]["axis"] == "y"
    assert np.isfinite(hyst[0]["deadband_mm"]) and hyst[0]["deadband_mm"] < 1.0


def test_second_order_fit_recovers_parameters():
    t = np.arange(0, 0.5, 0.01)
    y = analysis._second_order_step(t, 25.0, 0.7, 0.01, 0.8)
    fit = analysis.fit_step(t, y)
    assert abs(fit["wn"] - 25.0) < 0.5 and abs(fit["zeta"] - 0.7) < 0.03 and abs(fit["gain"] - 0.8) < 0.01


def test_friction_sweep_profile_and_half_difference():
    import friction_id as fid

    t, q, v = fid.sweep_profile(0.5, 0.3, 0.1, cycles=2)
    assert np.all(np.diff(t) > 0) and abs(q[0] - 0.5) < 1e-12 and abs(q[-1] - 0.5) < 1e-9
    assert q.max() <= 0.8 + 1e-9 and q.min() >= 0.2 - 1e-9 and np.abs(v).max() <= 0.1 + 1e-9
    assert np.allclose(np.gradient(q, t)[5:-5], v[5:-5], atol=0.01)  # positions and velocities agree
    # friction model: tau = gravity(q) + 0.6 sign(v) + 2 v  -> half difference = 0.6 + 2 * 0.1
    tau = 3.0 * np.sin(q) + 0.6 * np.sign(v) + 2.0 * v
    grid, half = fid.half_difference(q, v, tau, 0.1)
    assert len(grid) > 10 and np.allclose(half, 0.8, atol=2e-3)  # bins: gravity does not cancel exactly


def test_friction_compensation_overrides():
    import r3_friction
    from common import FRICTION_PRESET, Condition, friction_compensation, uses_friction

    comp = friction_compensation(scale=0.5)
    assert comp["friction.enabled"] is True and comp["friction.scale"] == 0.5
    assert len(comp["friction.coulomb"]) == 7 and all(c > 0 for c in comp["friction.coulomb"])
    assert all(v >= 0 for v in comp["friction.viscous"])  # the server refuses negative values
    assert "friction.enabled: false" in FRICTION_PRESET.read_text()  # off unless a condition asks
    assert uses_friction(Condition("x", [], osc=comp)) and not uses_friction(Condition("y", []))
    assert r3_friction.COMPENSATION["friction.coulomb"] == comp["friction.coulomb"]


def test_the_preset_reload_switches_the_compensation_off():
    from common import OSC_PRESET, load_preset

    class Client:
        def __init__(self, names):
            self.names, self.calls = names, []

        def load_param_config(self, path):
            self.calls.append(("load", path))

        def list_parameters(self):
            return self.names

        def set_parameters(self, params):
            self.calls.append(("set", params))

    with_friction = Client(["gains.k_pos_x", "friction.enabled"])
    load_preset(with_friction)
    assert with_friction.calls == [("load", OSC_PRESET), ("set", [("friction.enabled", False)])]
    without = Client(["gains.k_pos_x"])  # the server without the compensation
    load_preset(without)
    assert without.calls == [("load", OSC_PRESET)]


def test_friction_check(tmp_path):
    condition = Condition("comp_small", steps([0.001, 0.002], "x", dwell=0.3), tail=0.1)
    ft = FakeTime()
    robot = FakeRobot(ft)
    meta = {
        "task": "reach",
        "condition": condition.name,
        "reach": ReachTask(segments=condition.segments, start_q=Q_READY).describe((0, 0, 0.1534)),
        "osc": {"params": {"friction.enabled": True, "friction.scale": 0.7}},
    }
    with ExperimentLogger(LoggingConfig.to_file(str(tmp_path), run_name="r_comp"), metadata=meta) as logger:
        run = Run(logger, ft)
        run_episode(robot, condition, run, dry_run=False, **ft.env_kwargs())
        # the server's term, as recorded from /fr3/osc/friction_torque: a push on j1, none elsewhere
        for k in range(150):
            effort = [0.5 if k < 100 else 0.0] + [0.0] * 6
            logger.log_sample("friction_torque", {**{f"effort_{i}": e for i, e in enumerate(effort)}, **{f"velocity_{i}": 0.01 * (i == 0) for i in range(7)}}, timestamp_s=0.01 * k)
    check = analysis.friction_check(tmp_path / "r_comp")
    assert set(check["steps"]) == {1.0, 2.0}
    assert all(s["reached"] > 0.5 for s in check["steps"].values())  # the fake robot reaches its targets
    assert check["tau_f_max"][0] == 0.5 and check["tau_f_max"][1:] == [0.0] * 6
    assert check["qd_r_max"][0] == 0.01
    assert check["flips_per_s_rest"] == [0.0] * 7  # a push held one way is not hunting
    analysis.friction_report([tmp_path / "r_comp"])  # prints


def test_friction_check_without_the_term(tmp_path):
    run_dir, _ = record(tmp_path, Condition("small", steps([0.001], "x", dwell=0.3), tail=0.1), "r_plain")
    check = analysis.friction_check(run_dir)
    assert check["tau_f_max"] is None and 1.0 in check["steps"]


def test_hunting_is_flips_at_rest(tmp_path):
    condition = Condition("comp_small", steps([0.001], "x", dwell=0.5), tail=0.1)
    ft = FakeTime()
    robot = FakeRobot(ft)
    meta = {"task": "reach", "condition": condition.name, "reach": ReachTask(segments=condition.segments, start_q=Q_READY).describe((0, 0, 0.1534))}
    with ExperimentLogger(LoggingConfig.to_file(str(tmp_path), run_name="r_hunt"), metadata=meta) as logger:
        run_episode(robot, condition, Run(logger, ft), dry_run=False, **ft.env_kwargs())
        for k in range(200):  # +-0.3 Nm on j4, flipping every 20 ms: 25 flips/s
            e = 0.3 if (k // 2) % 2 == 0 else -0.3
            logger.log_sample("friction_torque", {**{f"effort_{i}": e * (i == 3) for i in range(7)}, **{f"velocity_{i}": 0.0 for i in range(7)}}, timestamp_s=0.01 * k)
    flips = analysis.friction_check(tmp_path / "r_hunt")["flips_per_s_rest"]
    assert flips[3] > 10 and max(flips[:3] + flips[4:]) == 0
