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

Fitted step responses (`analysis.py`, second order + dead time, 2026-12-16): the **robot follows
the designed response** (ωₙ 24.5-26.5 rad/s for √600 = 24.5; ζ 0.78-0.83 for 0.7 set; delay 0-9 ms;
72-100 % of each step reached), the **sim does not** (ωₙ ≈ 34 rad/s, ζ ≈ 1.27 for 24.5 and 1.0 set:
an extra pole). So the sim's own controller/plant is a gap to explain too (sim side, §3). Move lag:
robot 55-128 ms, sim 75 ms.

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

adl-python `feat/real`: sim options in contact_lab and `deploy/reach_counterpart.py <robot run>
--variant ...` writing `<run>/sim_<variant>/` (in progress).

## 7. Run order on the robot

All from franka-client, `pixi run -e humble python experiments/reach_sim2real/<script>`:

1. `r6_timing.py --dry-run` (4 min, nothing moves): timing distributions, recording on/off.
2. `friction_id.py` (~13 min): the friction per joint → fill `COMPENSATION` (R3) and the sim's
   friction variant.
3. `r1_baseline.py` (5 × 22 s), `r3_friction.py` (approaches, small steps), `r2_steps.py`
   (ζ 0.7 then 1.0: listen for the buzz), `r4_speed.py`.
4. Sim counterparts of each run (adl-python, `isaaclab` env): `reach_counterpart.py <run> --variant ...`,
   then `analysis.py <session>` prints robot vs variants.
5. Once the table is measured: `START_LOW` (R3), `PIVOT_TIP` (R5).
6. Once the compensation is on the mini-PC: `r3_friction.py --only comp_approach_ready --only
   comp_small_ready`, and R1 with it, vs the runs of step 3.

Analysis: `analysis.py <session.json> [...]` per condition; the runs replay in the run viewer
(`pixi run -e humble viz`).
