"""R3: friction. Deadband, hysteresis, torque held at rest; and the effect of the server's
friction compensation once it is deployed.

- `approach`: the same point reached slowly from below and from beyond, per axis: the gap
  between the two holds is the deadband.
- `small`: small steps (0.5 to 5 mm), where friction dominates: what fraction is reached.
Both from Q_READY and, once `START_LOW` is set, from a second posture (lower, as the pivot). The
joint torques held at rest (robot_state) bound the breakaway friction per joint; the per-joint
identification is `friction_id.py`.

With the compensation on the server (franka-server feat/pivot-sim2real, `friction.*`), run
`--only comp_*`: same programmes, term on, with the identified values
(`configs/controllers/osc/friction.yaml`, from `friction_id.py`); the term is recorded
(`friction_torque` stream: effort = torque added, velocity = its joint velocity reference).

    pixi run -e humble python experiments/reach_sim2real/r3_friction.py [--only approach_ready]
"""

from common import Condition, friction_compensation, parse_args, run_study
from fr3_gym.tasks import approaches, steps

# --- Parameters ---------------------------------------------------------------------------------
NAME = "r3"
APPROACH = approaches(target=0.02, overshoot=0.02, axes="xyz", travel=2.0, dwell=1.5)  # slow, 1 cm/s
SMALL = steps([0.0005, 0.001, 0.002, 0.005], "xyz", dwell=1.0)
# (m) fingertip, base frame: a second posture, lower and further out, in free air (> 10 cm above
# the table: its height is not measured yet). None: the *_low conditions are skipped.
START_LOW = None  # e.g. (0.45, 0.0, table_top_z + 0.12)
REPETITIONS = 2
# friction compensation (server, identified values); the comp* conditions need the server branch.
# Staged: scale 0 (the term computed and recorded, nothing added), 0.3, then 0.7.
COMPENSATION = friction_compensation(scale=0.7)
CONDITIONS = [
    Condition("approach_ready", APPROACH, repetitions=REPETITIONS),
    Condition("small_ready", SMALL, repetitions=REPETITIONS),
    Condition("approach_low", APPROACH, start_tip=START_LOW, repetitions=REPETITIONS),
    Condition("small_low", SMALL, start_tip=START_LOW, repetitions=REPETITIONS),
    Condition("comp0_small_ready", SMALL, osc=friction_compensation(scale=0.0), repetitions=1),
    Condition("comp03_small_ready", SMALL, osc=friction_compensation(scale=0.3), repetitions=REPETITIONS),
    Condition("comp_small_ready", SMALL, osc=COMPENSATION, repetitions=REPETITIONS),
    Condition("comp_approach_ready", APPROACH, osc=COMPENSATION, repetitions=REPETITIONS),
]
# comp* only with --only; *_low only once START_LOW is set
DEFAULT = [c.name for c in CONDITIONS if not c.name.startswith("comp") and (START_LOW or not c.name.endswith("_low"))]
NOTES = "R3 friction: approaches from both sides and small steps, two postures"

if __name__ == "__main__":
    args = parse_args(__doc__.split("\n")[0])
    args.only = args.only or DEFAULT
    if START_LOW is None and any(name.endswith("_low") for name in args.only):
        raise SystemExit("set START_LOW (free air, above the table) at the top of r3_friction.py first")
    run_study(NAME, CONDITIONS, NOTES, args)
