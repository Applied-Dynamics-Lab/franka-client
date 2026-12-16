"""R2: linear dynamics. Does k 600 with the set damping give the designed response?

Steps out and back along x, y, z of several sizes, at the robot's damping ratio (0.7) and the
sim's (1.0). The analysis fits ωₙ, ζ, delay and the fraction reached per step. ζ 1.0 once caused a
50-60 Hz limit cycle on the torque rate limiter (FINDINGS.md): listen, and stop (Ctrl-C, or the
user stop) if the arm buzzes; the server's tau_rate_limited_pct tells after the run.

    pixi run -e humble python experiments/reach_sim2real/r2_steps.py [--only zeta07]
"""

from common import Condition, parse_args, run_study
from fr3_gym.tasks import steps

# --- Parameters ---------------------------------------------------------------------------------
NAME = "r2"
SIZES = [0.002, 0.005, 0.01, 0.02]  # (m) step sizes (max target lead: 0.05)
DWELL = 1.0  # (s) hold after each step
REPETITIONS = 2
CONDITIONS = [
    Condition("zeta07", steps(SIZES, "xyz", DWELL), osc={"gains.damping_ratio_pos": 0.7, "gains.damping_ratio_rot": 0.7}, repetitions=REPETITIONS),
    Condition("zeta10", steps(SIZES, "xyz", DWELL), osc={"gains.damping_ratio_pos": 1.0, "gains.damping_ratio_rot": 1.0}, repetitions=REPETITIONS),
]
NOTES = "R2 steps: sizes x damping ratio"

if __name__ == "__main__":
    run_study(NAME, CONDITIONS, NOTES, parse_args(__doc__.split("\n")[0]))
