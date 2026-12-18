# Reach sim2real study: plan (2026-12-16)

The reach task (contact_lab's go-to-pose programme on `osc_controller`, no contact) isolates the
part of the pivot that is the controller and the arm. This study measures the gap between the
robot and the simulation on that part, explains each piece of it with a cause, and turns each
cause into a sim model (with ranges for training) or a robot-side fix. Afterwards the reach
programme stays as the regression test for every controller or sim change.

It runs in parallel with the pivot setup: it needs no camera, block or policy.

## 1. What we know (2026-12-15, one complete run, `reach_0_20261215_161756`, k 600 1/s², ζ 0.7)

| per segment | sim (MuJoCo, ζ 1.0) | robot |
|---|---|---|
| 1 cm step: rise time | 130-140 ms | 90-110 ms |
| 1 cm step: final error | 0.00 mm | 1.6-5.3 mm (+z worst) |
| 10 cm move: final error | 0.00 mm | 6-12 mm (z worst) |
| 10 cm move: tracking RMS | 4.7 mm | 7.6-12.1 mm |
| cross-axis peak | < 0.3 mm | 1.5-15 mm (z moves) |

Also: 2 of 3 runs aborted on timing (robot state 45 ms old; loop 23 ms late); orientation drifts
up to 11.5° in yaw (j7) and 1-2.5° in pitch/roll (FRICTION_COMPENSATION_PLAN.md, server).

Reading: the steady-state errors, their sign flipping with the direction, the cross-axis errors
and the yaw drift point to joint friction, which the sim does not model. That is one run: no
spread yet.

Fitted step responses (`analysis.py`, second order + dead time, 2026-12-16): the robot fits
ωₙ 24.5-26.5 rad/s (√600 = 24.5), ζ 0.78-0.83 (0.7 set), 72-100 % of each step reached. The sim
**also follows its design** (ωₙ 24-25, ζ 0.99-1.03, `reach_counterpart.py` runs). The earlier
ωₙ 34 / ζ 1.27 of the stored sim run was a logging offset: contact_lab's `run_episode` logs each
action with the state *after* that control step, fr3_gym with the state it was computed from
(10 ms apart); an ideal ζ 1 response shifted by 10 ms fits exactly 34.6 / 1.29.
`reach_test.py --compare` still has that offset (settle time and move RMS; not rise or final error).

First sim counterparts of `reach_0_20261215_161756` (2026-12-16, MuJoCo native joint friction):

- Friction reproduces the **pattern**: stops short in the direction of motion, cross-axis errors
  on z segments of the same shape, x/y steps never reaching 90 %, and the robot's apparent
  ζ ≈ 0.8 (friction raises the fitted ζ of the ζ 0.7 sim to 0.77-0.98).
- **Magnitude** needs more friction than 0.5 Nm: with Coulomb = the robot's held torques at rest
  (`[1.1, 1.3, 0.9, 1.9, 0.9, 0.8, 0.25]` Nm) the z-move final error is 9.7 / 9.2 mm (robot 11.7 /
  12.1) and the cross-axis peak 12.5 / 12.1 mm (robot 13.5 / 12.8). `friction_id.py` will give
  the real values.
- **Unexplained**: x/y moves lag about half as much in sim (-3.5 mm) as on the robot (-6.7 mm)
  with every friction set tried. Candidates: viscous friction, the robot's model errors
  (mass/inertia, Λ), torque limits; R4 (speed) separates them.
- 2 ms command delay and the 1 Nm/ms rate limit change nothing here.

R6, first session (2026-12-16, `session_r6_20261216_173047`, 4 × 60 s shadow runs): lateness and
state age p99 ≈ 1 ms, but 1-3 stalls per minute of 90-135 ms in every run, the loop late and the
state old by the same amount and every stream silent at once, with or without the 1 kHz robot
state recorded. The loop never waits on the state, so the whole client process stopped. Suspect:
Python's garbage collector (a full collection takes ~50 ms offline with the study's imports,
47 → 0.9 ms after `gc.freeze()`). fr3_gym now logs `gc_ms` / `gc_gen` per step and has
`gc_during_episode="freeze" | "off"`; R6 rerun with `gc_on` / `gc_freeze` / `gc_off` decides it.

R6, second session (2026-12-17, `session_r6_20261217_105044`): **confirmed**. `gc_on`: 1-2 stalls
a minute, each a 73 ms full collection; `gc_freeze`: no stall in 2 min, worst lateness 0.8 ms
(collections ≤ 16 ms). `freeze` is now the study's default (`Condition.gc_during_episode`).
Both sessions that day ended with the server dying (libfranka reflex
`communication_constraints_violation`, `ros2_control_node` terminated): libfranka's
`command_success_rate` fell from 1.0 to 0.3-0.7 about 3.5 min into each session (4th run) and
stayed low until the reflex, with `joint_trajectory_controller` holding and the client only
reading (dry run). A mini-PC ↔ robot link / real-time problem, not the client's; to diagnose on
the server side. The study now stops when no robot state arrives for 1 s after an abort.

R6 third session (2026-12-17, `session_r6_20261217_153246`), robot state decoded on read:
- separate recorder, collector on: one full collection in 2 min (58 ms, 8 s into the first run;
  none in the second), against one a minute before;
- separate recorder, frozen: no collection at all (longest 0.03 ms), no stall, lateness 0;
- recorder in the loop's process, collector on: as before, 2 stalls a minute (83-86 ms
  collections, plus 34-40 ms pauses without one).
The separate recorder kept every robot state (1000 Hz, longest gap 2 ms). No server fault in
the 7 min (command success 1.0). Kept: separate recorder (default) and `freeze` (default, a margin
that costs nothing).

## 2. Questions, one experiment each

| # | Question | Conditions (robot) | Measured | Sim counterpart |
|---|---|---|---|---|
| R1 | Is the gap systematic? Baseline and repeatability | nominal programme × 5, Q_READY, ζ 0.7 | per-segment metrics, mean ± spread; timing aborts | nominal |
| R2 | Linear dynamics: does k 600 / ζ give the designed response? | steps ±2, 5, 10, 20 mm per axis; ζ 0.7 and 1.0 (watch the rate limiter) | fitted ωₙ, ζ, delay per axis and amplitude | same steps, ζ 0.7 and 1.0 |
| R3 | Friction: deadband, hysteresis, per-joint Coulomb | approach the same targets from both sides (slow ramps), small steps 0.5-5 mm, 2-3 postures | final error vs direction / amplitude; joint torques at standstill → `f_c` per joint | + joint friction model, fitted |
| R4 | Speed: lag and latency | 10 cm moves in 0.5, 1, 1.5, 3 s | tracking RMS vs speed; delay (target → tip cross-correlation) | + delay |
| R5 | The pivot's workspace | programme at the pivot start pose (low, near the table), amplitudes of the policy (≤ 3 cm) | as R1 | same pose |
| R6 | Timing: why the loop aborts | long shadow runs (`--dry-run`, nothing moves), camera off / on | lateness, state age distributions; abort causes | — |

Order: R6 and R1 first (cheap, and timing aborts spoil every other run), then R3 (the biggest
gap), R2, R4, R5.

## 3. Closing the loop on the sim

The sim counterpart of a robot run is built from the run itself: the robot run stores its
programme (segments, start pose, controller settings) in its metadata, and a sim script replays
that programme in contact_lab with chosen sim variants. No second list of conditions to keep in
sync (as `sim_counterpart.py` for the pivot).

Sim variants, added one at a time to explain the gap:
1. nominal (today's sim);
2. ζ of the robot (0.7);
3. + joint Coulomb (and viscous) friction from R3;
4. + command / state delay from R4;
5. + torque rate limit (1 Nm/tick), if R2 shows its effect.

Pass criterion per variant: per-segment metrics within the robot's spread (R1), or the plan's
"within ~20 % of sim" for rise time and overshoot. The variant that passes gives the colleague the
models and randomization ranges for training (joint friction, delay, ζ).

## 4. Robot-side fixes (after the gap is explained)

- Joint friction compensation in `osc_controller` (FRICTION_COMPENSATION_PLAN.md, server, off by
  default): **implemented** 2026-12-16, franka-server `feat/pivot-sim2real` 60c7467 (local, not
  pushed): `friction.*` parameters (runtime), `/fr3/osc/friction_torque` (tau_f, qd_r), unit tests
  and colcon build pass; not loaded on a robot yet. Needs a server deploy, so it waits for the
  mini-PC (do not modify it while others use it). `friction_id.py` gives its `coulomb`; R1/R3
  rerun with it on (`comp_*`) are its validation; robot checklist in the plan's §5.5.
  Client side ready (2026-12-18): identified values in `configs/controllers/osc/friction.yaml` (since merged into `pivot.yaml`)
  (session 20261217_144849, commanded torque: Coulomb 0.53-1.86 Nm, viscous where positive; off),
  separate from `pivot.yaml` because a server without `friction.*` refuses the whole file;
  `common.friction_compensation(scale)` turns it on for a condition (R3 `COMPENSATION`, scale 0.7),
  the run then records `/fr3/osc/friction_torque` (`friction_torque` stream); every preset reload
  switches it off again (`load_preset`); a `comp_*` condition on a server without it stops at once.
  Staged test once deployed: scale 0 (signals only: `qd_r` during a reach, zero at rest), 0.3
  (hold, small steps: no hunting), 0.7 (`comp_*` vs the same programmes without).
  **Result (2026-12-18, `session_r3_20261218_151314`, deployed on the mini-PC):** scale 0 = baseline
  (term computed, nothing added). Median final error on small steps 0.5/1/2/5 mm: off 1.4/1.35/1.43/1.77,
  0.3: 0.72/0.78/0.95/1.37, 0.7: 0.35/0.48/0.67/1.01 mm; fraction of the step made along its axis off 6/13/35/63 %, 0.7 22/42/63/81 %; rise ~120 → ~80 ms; approaches' final
  error 7.1 → 2.6 mm, deadband x 5.8 → 2.1, y 6.9 → 3.9, z 0.87 → 0.31 mm. No hunting: sign flips at
  rest ≤ 1.8/s and the same at 0.3 and 0.7 (structural, not gain driven). Left: ~1 mm on z steps, the
  term held at rest (j4 0.44 Nm, j5-j7 ~0.2-0.3 Nm) outside the deadband. Keep 0.7; R3 now ends with
  scale 1.0 (`comp10_*`) to test going further.
  **Scale 1.0 (2026-12-18, `session_r3_20261218_154852`, with off and 0.7 again):** small steps 0.5/1/2/5
  mm final error 0.32/0.42/0.49/0.47 mm (0.7: 0.34/0.50/0.70/1.06; off 1.5/1.4/1.5/1.8), along-axis
  38/50/80/100 % (0.7: 25/44/65/80 %); rise 71 ms (0.7 83, off 131); approaches final error 1.05 mm
  (0.7 2.6, off 7.1), deadband x 1.55 / y 1.51 / z 0.27 mm (0.7: 2.2/4.0/0.25); term at rest lower
  (j4 0.2 Nm vs 0.4). No hunting (flips at rest as at 0.7). **Default scale now 1.0**, and since then in `pivot.yaml`, on (friction.yaml removed): every run of
  the study and the pivot runs compensate; R3's uncompensated conditions switch it off (`NO_FRICTION`);
  hunting stop raised to 5 flips/s (the step reversals alone reach ~2/s).
- Timing fixes from R6 (client side).

## 5. Decisions (2026-12-16, user)

- Scope: explain the gap in the sim **and** fix the robot now: the server friction compensation is
  implemented on franka-server `feat/pivot-sim2real` (local, not pushed); its deploy on the
  mini-PC waits for a slot with the other users (default off).
- Sim options (damping ratio, joint friction, delays, torque rate limit) go **in contact_lab**
  (adl-python `feat/real`), defaults unchanged, reusable for training randomization.

## 6. What is built

franka-client `experiments/reach_sim2real/` (runs in `$FRANKA_DATA_DIR/reach_sim2real/`):

| file | |
|---|---|
| `common.py` | `Condition` (programme, osc overrides, start fingertip, reps), `run_study`: preset + overrides, one recorded run per repetition, metadata for the sim counterpart (`reach`: segments, start_q, rate, tip; `osc`: settings read back), session file, summary after each run; stops on non-timing aborts |
| `r1_baseline.py` ... `r6_timing.py` | one script per question (§2), conditions at the top; R5 and R3's low posture refuse to run until their pose is set (table height not measured) |
| `friction_id.py` | per-joint Coulomb/viscous from constant-speed sweeps (server plan step 1), → `friction_id_<stamp>.yaml`; fingertip stays 0.35-0.53 m (model), ~13 min |
| `analysis.py` | summary, step fits, move lags, holds (joint torques at rest), hysteresis, per-condition mean ± std, robot vs `sim_<variant>` tables |
| `test_offline.py` | plumbing on fr3_gym's fake robot, the fit, the sweep profile and friction extraction |

fr3_gym: `steps`, `moves`, `approaches` programme builders, `ReachTask.describe()`,
`segments_from_dicts`; `reach_metrics` ignores the tail after the programme.

adl-python `feat/real` 06db56d (not pushed): contact_lab options, defaults unchanged
(`FingertipOSC`: `damping_ratio`, `rotation_damping_ratio`, `target_delay`, `torque_rate_limit`;
`JointFriction(coulomb, viscous, model="native"|"tanh")`, native = MuJoCo `frictionloss`, holds
static friction; `ReachConfig`: `start_q`, `friction`, `command_delay`, `observation_delay`) and
`deploy/reach_counterpart.py <robot run> [--variant nominal|zeta|friction|full] [--coulomb ...]
[--variants-file yaml]` → `<run>/sim_<variant>/` (~10 s per variant), tests
`packages/contact_lab/tests/test_reach_sim2real.py`.

## 7. Run order on the robot

All from franka-client, `pixi run -e humble python experiments/reach_sim2real/<script>`:

1. `r6_timing.py --dry-run` (6 min, nothing moves): stalls with the collector on / frozen / off;
   `analysis.py --timing <session>`. Then use the winning `gc_during_episode` in `common.py` (and
   in run_fr3.py) for every later run.
2. `friction_id.py` (~13 min): the friction per joint → `friction.*` in `configs/controllers/osc/pivot.yaml`
   (done, 2026-12-17) and the sim's friction variant.
3. `r1_baseline.py` (5 × 22 s), `r3_friction.py` (approaches, small steps), `r2_steps.py`
   (ζ 0.7 then 1.0: listen for the buzz), `r4_speed.py`.
4. Sim counterparts of each run (adl-python, `isaaclab` env): `reach_counterpart.py <run> --variant ...`,
   then `analysis.py <session>` prints robot vs variants.
5. Once the table is measured: `START_LOW` (R3), `PIVOT_TIP` (R5).
6. Once the compensation is on the mini-PC: `r3_friction.py --only comp_approach_ready --only
   comp_small_ready`, and R1 with it, vs the runs of step 3.

Analysis: `analysis.py <session.json> [...]` per condition; the runs replay in the run viewer
(`pixi run -e humble viz`).
