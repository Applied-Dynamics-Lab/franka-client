"""R4: speed. How does the tracking lag grow with speed, and is there a delay beyond the
second-order lag (about 2ζ/ωₙ: 57 ms at ζ 0.7)?

10 cm minimum-jerk moves out and back along x, y, z, at several durations (peak speed 1.875 x
size / duration: 0.375 m/s at 0.5 s).

    pixi run -e humble python experiments/reach_sim2real/r4_speed.py
"""

from common import Condition, parse_args, run_study
from fr3_gym.tasks import moves

# --- Parameters ---------------------------------------------------------------------------------
NAME = "r4"
SIZE = 0.10  # (m)
TIMES = [0.75, 1.0, 1.5, 3.0]  # (s) move durations; 0.75 s: 0.25 m/s peak (lead stays < 5 cm)
REPETITIONS = 2
CONDITIONS = [Condition("speeds", moves(SIZE, TIMES, "xyz", dwell=1.0), repetitions=REPETITIONS)]
NOTES = "R4 speed: 10 cm moves at several durations"

if __name__ == "__main__":
    run_study(NAME, CONDITIONS, NOTES, parse_args(__doc__.split("\n")[0]))
