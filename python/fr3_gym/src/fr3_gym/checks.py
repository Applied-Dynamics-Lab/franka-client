"""Checks of the force path before the first policy episode (stage 2, SIM2REAL_PLAN.md).

Ports of adl-python's ``run_policy.py --check-ft`` / ``--check-ff`` onto `FR3Env`:

- `check_ft`: the sign and frame of the measured wrench. Press the fingertip DOWN by hand: the
  force on the hand must be negative along base z, and the flange-frame force must change.
- `check_ff`: the sign and size of the feedforward force law. In free air, +5 N along base y must
  move the fingertip by about F / (Λ_y k) (inertia-decoupled law, force added in N after it):
  ~+1.8 mm at the ready pose (Λ_y ≈ 4.6 kg, k = 600 1/s²).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .clock import FixedRateClock
from .env import FR3Env


def check_ft(env: FR3Env, duration: float = 20.0, period: float = 0.2, out=print) -> list[NDArray]:
    """Print the wrench while someone presses the fingertip down; returns the base-frame forces.

    Arm held (`FR3Env.move_to_start`) or not: only reads the state.
    """
    out("[check-ft] press the fingertip DOWN by hand: base z force must be negative, flange-frame force must change")
    clock = FixedRateClock(period, now=env._now, sleep=env._sleep)
    clock.start()
    forces = []
    for _ in range(max(1, int(round(duration / period)))):
        clock.wait()
        s = env.read_state()
        forces.append(s.force_base.copy())
        out(f"base F {np.round(s.force_base, 2)}  flange F {np.round(s.wrench_flange[:3], 2)}  flange M {np.round(s.wrench_flange[3:], 3)}")
    return forces


@dataclass(frozen=True)
class FeedforwardCheck:
    """`check_ff` result [mm]."""

    displacement: NDArray  # fingertip motion while the force was applied
    expected: float  # along the force: F / (Λ k)

    @property
    def along(self) -> float:
        return float(self.displacement[1])

    @property
    def sign_ok(self) -> bool:
        return self.along > 0

    @property
    def magnitude_ok(self) -> bool:
        return 0.4 < abs(self.along) / self.expected < 2.5


def check_ff(env: FR3Env, force: float = 5.0, hold: float = 1.0, inertia: float = 4.6, stiffness: float = 600.0, out=print) -> FeedforwardCheck:
    """Apply `force` N along base +y in free air for `hold` s; compare the motion with the model.

    Needs the arm held at the start pose (`FR3Env.move_to_start`), a task with ``sends_force``,
    and ``feedforward.wrench: true``. The target stays where it was; the force is zeroed after.
    """
    if not env.task.sends_force:
        raise ValueError("check_ff needs a task with sends_force (e.g. TargetTask())")
    if env.dry_run:
        raise RuntimeError("check_ff moves the arm: not in dry run")
    if not env._held:
        raise RuntimeError("move_to_start() before check_ff()")
    target = env.target.copy()
    tip0 = env.read_state().fingertip.copy()
    f = np.array([0.0, force, 0.0])
    clock = FixedRateClock(env.clock.period, now=env._now, sleep=env._sleep)
    clock.start()
    try:
        for _ in range(max(1, int(round(hold / clock.period)))):
            env.force = env.safety.cap_force(f)
            env._publish(target, env.force)
            clock.wait()
            s = env.read_state()
            reason = env.safety.check_state(s, env._now())
            if reason is not None:
                raise RuntimeError(f"check_ff stopped: {reason}")
        tip = env.read_state().fingertip.copy()
    finally:
        env.force = np.zeros(3)
        env._publish(target, env.force)
    result = FeedforwardCheck(displacement=1e3 * (tip - tip0), expected=1e3 * force / (inertia * stiffness))
    out(
        f"[check-ff] +{force:g} N along y moved the fingertip {result.along:+.2f} mm in y (expected about +{result.expected:.1f} mm): "
        + ("sign OK" if result.sign_ok else "WRONG SIGN")
    )
    if not result.magnitude_ok:
        out("[check-ff] WARNING: magnitude far from the model (force scaled by the controller, saturated, or feedforward.wrench off?). Do not run episodes until understood.")
    return result
