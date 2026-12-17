"""R6: timing. Why do runs abort on a stale robot state or a late loop?

Long shadow runs (nothing moves; the safety limits on timing are relaxed so the run goes on and
the distributions are recorded), the client's loop at 100 Hz.

First session (2026-12-16, `session_r6_20261216_173047`): 1-3 stalls per minute of 90-135 ms, the
loop late and the robot state old by the same amount, every stream silent at once, with or without
the 1 kHz robot state recorded. The loop does not wait for the state, so the whole client process
stopped: suspected Python's garbage collector (a full collection stops every thread). Now: the
collector as usual, frozen (`gc.freeze()` at the start: a full collection 47 -> 0.9 ms offline)
and off during the episode (FR3Env `gc_during_episode`); the ``gc_ms`` /
``gc_gen`` columns tell whether each stall is a collection. Run the camera too (`fr3 camera` in
another terminal) for the pivot's load once this is settled.

    pixi run -e humble python experiments/reach_sim2real/r6_timing.py --dry-run
    pixi run -e humble python experiments/reach_sim2real/analysis.py --timing $FRANKA_DATA_DIR/reach_sim2real/session_r6_<...>.json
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
    Condition("gc_on", HOLD, limits=RELAXED, repetitions=REPETITIONS, gc_during_episode="on"),
    Condition("gc_freeze", HOLD, limits=RELAXED, repetitions=REPETITIONS, gc_during_episode="freeze"),
    Condition("gc_off", HOLD, limits=RELAXED, repetitions=REPETITIONS, gc_during_episode="off"),
]
NOTES = "R6 timing: shadow runs, garbage collector on or off during the episode"

if __name__ == "__main__":
    args = parse_args(__doc__.split("\n")[0])
    if not args.dry_run:
        raise SystemExit("R6 is shadow runs only: add --dry-run")
    run_study(NAME, CONDITIONS, NOTES, args)
