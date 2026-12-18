"""R5: the pivot's workspace. The reach where the pivot happens: low, in front of the block,
with the amplitudes of the policy (its setpoint leads the fingertip by up to 2-3 cm).

PIVOT_TIP must be set to the real start of the pivot (run_fr3.py's `low` start: the fingertip
2 cm in front of the block's near face, at push height), with the table top's height measured,
and the block removed (free air). It is None until then: the script refuses to run.

    pixi run -e humble python experiments/reach_sim2real/r5_pivot_pose.py
"""

from common import Condition, parse_args, run_study
from fr3_gym.tasks import moves, steps

# --- Parameters ---------------------------------------------------------------------------------
NAME = "r5"
PIVOT_TIP = None  # (m) fingertip, base frame, e.g. (0.45, -0.07, table_top_z + 0.025): MEASURE
REPETITIONS = 3
PROGRAMME = steps([0.005, 0.01, 0.02], "xyz", dwell=1.0) + moves(0.03, [0.3, 0.6], "xyz", dwell=1.0)
CONDITIONS = [Condition("pivot_pose", PROGRAMME, start_tip=PIVOT_TIP, repetitions=REPETITIONS)]
NOTES = "R5 pivot workspace: small steps and moves at the pivot start"

if __name__ == "__main__":
    if PIVOT_TIP is None:
        raise SystemExit("set PIVOT_TIP (the measured pivot start, free air) at the top of r5_pivot_pose.py first")
    run_study(NAME, CONDITIONS, NOTES, parse_args(__doc__.split("\n")[0]))
