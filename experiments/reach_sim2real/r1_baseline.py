"""R1: baseline and repeatability. Is the robot-sim gap systematic?

contact_lab's nominal reach programme (1 cm steps, 10 cm moves along x, y, z), from Q_READY, on
osc_controller as the sim (pivot.yaml: k 600, ζ 0.7), repeated. Compare the spread over the
repetitions with the gap to the sim.

    pixi run -e humble python experiments/reach_sim2real/r1_baseline.py [--dry-run] [--reps N]
    pixi run -e humble python experiments/reach_sim2real/analysis.py $FRANKA_DATA_DIR/reach_sim2real/session_r1_<...>.json
"""

from common import Condition, parse_args, run_study
from fr3_gym.tasks import ReachConfig, reach_programme

# --- Parameters ---------------------------------------------------------------------------------
NAME = "r1"
REPETITIONS = 5
CONDITIONS = [
    Condition("nominal", reach_programme(ReachConfig()), repetitions=REPETITIONS),
]
NOTES = "R1 baseline: nominal reach programme, repeated"

if __name__ == "__main__":
    run_study(NAME, CONDITIONS, NOTES, parse_args(__doc__.split("\n")[0]))
