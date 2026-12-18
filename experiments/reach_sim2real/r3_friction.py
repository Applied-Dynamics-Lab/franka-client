"""R3: friction. Deadband, hysteresis, torque held at rest; and the effect of the server's
friction compensation once it is deployed.

- `approach`: the same point reached slowly from below and from beyond, per axis: the gap
  between the two holds is the deadband.
- `small`: small steps (0.5 to 5 mm), where friction dominates: what fraction is reached.
Both from Q_READY and, once `START_LOW` is set, from a second posture (lower, as the pivot). The
joint torques held at rest (robot_state) bound the breakaway friction per joint; the per-joint
identification is `friction_id.py`.

The server's friction compensation (franka-server feat/pivot-sim2real, `friction.*`, identified
values from `friction_id.py`) is on in pivot.yaml (scale 1.0) since 2026-12-18; the uncompensated
conditions switch it off. The comp* conditions step it up on the same programmes: scale 0 (the term
computed and recorded, nothing added), 0.3, 0.7, 1.0 (the setting kept, R3 2026-12-18).
The term is recorded (`friction_torque` stream: effort = torque added, velocity = its joint
velocity reference); after each such run the study stops if it flips sign at rest (hunting,
`common.HUNTING_FLIPS_PER_S`). Everything in one session (~8 min), so the baseline and the
compensated runs see the same joint temperatures.

    pixi run -e humble python experiments/reach_sim2real/r3_friction.py           # all, in order
    pixi run -e humble python experiments/reach_sim2real/analysis.py --friction $FRANKA_DATA_DIR/reach_sim2real/session_r3_<stamp>.json
    pixi run -e humble python experiments/reach_sim2real/analysis.py $FRANKA_DATA_DIR/reach_sim2real/session_r3_<stamp>.json
"""

from common import NO_FRICTION, Condition, friction_compensation, parse_args, run_study
from fr3_gym.tasks import approaches, steps

# --- Parameters ---------------------------------------------------------------------------------
NAME = "r3"
APPROACH = approaches(target=0.02, overshoot=0.02, axes="xyz", travel=2.0, dwell=1.5)  # slow, 1 cm/s
SMALL = steps([0.0005, 0.001, 0.002, 0.005], "xyz", dwell=1.0)
# (m) fingertip, base frame: a second posture, lower and further out, in free air (> 10 cm above
# the table: its height is not measured yet). None: the *_low conditions are skipped.
START_LOW = None  # e.g. (0.45, 0.0, table_top_z + 0.12)
REPETITIONS = 2
# friction compensation (server, identified values), stepping up; off in the first four
COMPENSATION = friction_compensation(scale=0.7)
CONDITIONS = [  # run in this order
    Condition("small_ready", SMALL, osc=NO_FRICTION, repetitions=REPETITIONS),
    Condition("approach_ready", APPROACH, osc=NO_FRICTION, repetitions=REPETITIONS),
    Condition("small_low", SMALL, osc=NO_FRICTION, start_tip=START_LOW, repetitions=REPETITIONS),
    Condition("approach_low", APPROACH, osc=NO_FRICTION, start_tip=START_LOW, repetitions=REPETITIONS),
    Condition("comp0_small_ready", SMALL, osc=friction_compensation(scale=0.0), repetitions=1),
    Condition("comp03_small_ready", SMALL, osc=friction_compensation(scale=0.3), repetitions=REPETITIONS),
    Condition("comp_small_ready", SMALL, osc=COMPENSATION, repetitions=REPETITIONS),
    Condition("comp_approach_ready", APPROACH, osc=COMPENSATION, repetitions=REPETITIONS),
    Condition("comp10_small_ready", SMALL, osc=friction_compensation(scale=1.0), repetitions=REPETITIONS),
    Condition("comp10_approach_ready", APPROACH, osc=friction_compensation(scale=1.0), repetitions=REPETITIONS),
]
# all of them; *_low only once START_LOW is set
DEFAULT = [c.name for c in CONDITIONS if START_LOW or not c.name.endswith("_low")]
NOTES = "R3 friction: approaches from both sides and small steps, two postures"

if __name__ == "__main__":
    args = parse_args(__doc__.split("\n")[0])
    args.only = args.only or DEFAULT
    if START_LOW is None and any(name.endswith("_low") for name in args.only):
        raise SystemExit("set START_LOW (free air, above the table) at the top of r3_friction.py first")
    run_study(NAME, CONDITIONS, NOTES, args)
