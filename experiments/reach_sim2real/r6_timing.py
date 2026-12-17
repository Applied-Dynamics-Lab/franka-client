"""R6: timing. Why do runs abort on a stale robot state or a late loop?

Long shadow runs (nothing moves; the safety limits on timing are relaxed so the run goes on and
the distributions are recorded), the client's loop at 100 Hz.

First session (2026-12-16, `session_r6_20261216_173047`): 1-3 stalls per minute of 90-135 ms, the
loop late and the robot state old by the same amount, every stream silent at once, with or without
the 1 kHz robot state recorded. The loop does not wait for the state, so the whole client process
stopped: suspected Python's garbage collector (a full collection stops every thread). Now: the
collector as usual, frozen (`gc.freeze()` at the start: a full collection 47 -> 0.9 ms offline)
and off during the episode (FR3Env `gc_during_episode`); the ``gc_ms`` /
``gc_gen`` columns tell whether each stall is a collection.

Second session (2026-12-17, `session_r6_20261217_105044`): each stall is a 73 ms full collection;
frozen, none in 2 min. Most of the garbage came from decoding the 1 kHz robot state in the loop's
process (0.4 ms of Python per message, ~40 % of a core). Now `Robot` keeps it serialized and
decodes it when read, and the run is recorded by a separate process (with every robot state, 1 kHz).
Third session: does that remove the stalls without the freeze? ``gc_on_in_process`` keeps the
recorder in the loop's process (robot state at 100 Hz), to separate the two changes. Run the camera
too (`fr3 camera` in another terminal) for the pivot's load.

Third session (2026-12-17, `session_r6_20261217_153246`), robot state decoded on read:
- separate recorder, collector on: one full collection in 2 min (58 ms, 8 s into the first run;
  none in the second), against one a minute before;
- separate recorder, frozen: no collection at all (longest 0.03 ms), no stall, lateness 0;
- recorder in the loop's process, collector on: as before, 2 stalls a minute (83-86 ms
  collections, plus 34-40 ms pauses without one).
The separate recorder kept every robot state (1000 Hz, longest gap 2 ms). No server fault in
the 7 min (command success 1.0). Kept: separate recorder (default) and `freeze` (default, a margin
that costs nothing).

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
    Condition("gc_on_in_process", HOLD, limits=RELAXED, repetitions=REPETITIONS, gc_during_episode="on", recorder="in_process"),
]
NOTES = "R6 timing: shadow runs, robot state decoded on read, recorder in a separate process or not, collector on or frozen"

if __name__ == "__main__":
    args = parse_args(__doc__.split("\n")[0])
    if not args.dry_run:
        raise SystemExit("R6 is shadow runs only: add --dry-run")
    run_study(NAME, CONDITIONS, NOTES, args)
