"""R6: timing. Why do runs abort on a stale robot state or a late loop?

Long shadow runs (nothing moves; the safety limits on timing are relaxed so the run goes on and
the distributions are recorded): the client's loop at 100 Hz, with and without the 1 kHz
FrankaRobotState being recorded (the recorder's callbacks share the robot's executor). Run it
with the camera on too (`fr3 camera` in another terminal, or reach.py --camera) for the
pivot's load. Then the same on a moving arm: R1's runs carry the same timing streams.

    pixi run -e humble python experiments/reach_sim2real/r6_timing.py --dry-run
"""

from dataclasses import replace

from common import LIMITS, Condition, parse_args, run_study
from fr3_gym.tasks import Segment

# --- Parameters ---------------------------------------------------------------------------------
NAME = "r6"
DURATION = 60.0  # (s) per run
REPETITIONS = 2
HOLD = [Segment("step", (0.0, 0.0, 0.0), 0.0, DURATION)]  # the target stays where the fingertip is
RELAXED = replace(LIMITS, max_state_age=1.0, max_lateness=100.0)  # record, do not abort
CONDITIONS = [
    Condition("no_state_recording", HOLD, record_robot_state=False, limits=RELAXED, repetitions=REPETITIONS),
    Condition("state_recording", HOLD, record_robot_state=True, limits=RELAXED, repetitions=REPETITIONS),
]
NOTES = "R6 timing: shadow runs, robot state recorded or not"

if __name__ == "__main__":
    args = parse_args(__doc__.split("\n")[0])
    if not args.dry_run:
        raise SystemExit("R6 is shadow runs only: add --dry-run")
    run_study(NAME, CONDITIONS, NOTES, args)
