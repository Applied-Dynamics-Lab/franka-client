# Sim2Real plan: nonprehensile pivot on the FR3

Status: implementation started (2026-12-09): `fr3_gym` core + `ReachTask` (stage 1), see §6. Branch `feat/client-api` (franka-client), franka-server `osc_ctrl`.
Source of the task: adl-python `feat/newton-bristle` (a6a349b, 2026-11-25, WIP), package
`contact_lab` (`tasks/pivot/{task,learning}.py`, `control.py`) and `projects/nonprehensile/`
(`TODO.md` "Sim-to-real" lists the same four steps as below). The final policy and training code
are still being changed by the colleague; this plan fixes the **interface** so both sides can move.

## 1. What has to be reproduced on the robot

| Sim (contact_lab, 30-dim deployable obs) | Real robot | Where |
|---|---|---|
| Fingertip: sphere r 15 mm, 5 cm past `fr3_hand_tcp` (0.2604 m from link7), μ ≈ 1.5 | 3D-printed tip + rubber cover; measure true offset | hardware |
| Block 20×10×5 cm, 0.2 kg, μ_block 0.3; table μ 0.8 (pivot edge needs ≥ 0.57) | block + table surface to match, measure μ | hardware |
| Table top at **z = 0.30 m in the robot base frame**, block at (0.45, 0) | real table height vs. base; obs uses absolute q, so either a platform or retrain at the real height | deferred |
| Policy 50 Hz, action 3-D Δ fingertip target ×1 cm, `next_target`: lead ≤ 3 cm, workspace box | same, in Python, **bit-identical to `next_target`** | client |
| Inertia-decoupled OSC on the fingertip, Kp 600 1/s² (pos and rot), critical damping, null space → `Q_READY` (25 / 10), orientation held at reset, 500 Hz | `osc_controller` (server, 1 kHz) with matching preset | server |
| Obs: q, dq (raw), last action, flange wrench in link7 frame (/5 N, /0.5 N·m, clip ±3), fingertip − point (/0.1), target − fingertip (/0.03), tilt cmd π/2 | 1 kHz joint states, FK to fingertip, wrench from `O_F_ext_hat_K` (no F/T sensor), point measured once | client |
| Manipulation point measured once per episode (±5 mm noise in training) | jig at a known pose + fingertip touch-off | client |
| Episode 8 s, start at `approach_configuration` q0 (in run `config.json`) | `move_to_joints(q0)` via JTC, then switch to OSC | client |
| Policy: rsl_rl TorchScript `exported/policy.pt` (30 → 3) | `torch.jit.load`, CPU | client |

Not in sim today, all real: joint friction (zeroed on purpose), wrench noise/bias/latency (sim
wrench is exact and taken at the fingertip centre), command/obs latency, torque rate limit. Seeds
peaked at 5-120 N push force in sim, so force limiting on the robot is required.

## 2. Architecture

```
 client PC (franka-client)                                 mini-PC (franka-server)
 ┌────────────────────────────────────────────┐            ┌──────────────────────────────┐
 │ experiments/pivot_sim2real/run.py          │            │ osc_controller  (1 kHz, RT)  │
 │  └ fr3_gym: FR3Env + PivotTask (50 Hz)     │ target_pose│  Λ(Kp e + Kd ė), posture,    │
 │     raw obs ← Robot state (1 kHz q,dq,     │ ─────────► │  contact limit, Δτ lim,      │
 │                   O_F_ext_hat_K, FK)       │            │  error clamp, collision thr. │
 │            ← block pose / tilt (camera)    │ ◄───────── │ joint_states 1 kHz,          │
 │     policy.pt (torch.jit, CPU)             │  state     │ franka_robot_state, ee_state │
 │     next_target (contact_lab.deploy)       │            ├──────────────────────────────┤
 │     SafetyMonitor, robot.record(...)       │ ◄───────── │ realsense2_camera (D435f,USB)│
 └────────────────────────────────────────────┘ block_pose │  └ block_tracker (non-RT     │
                                                 (+ images │     cores) → block pose,tilt │
                                                 on demand)└──────────────────────────────┘
```

- **Policy on the client, OSC on the server.** The policy is 50 Hz orchestration, the torque law is
  real time; this follows the repo rule (no torque-level logic in the client). No new message types:
  the client sends the fingertip target as an EE `target_pose` (fixed orientation), which the
  existing `osc_controller` already takes.
- **One source of truth for the task maths.** `next_target`, `policy_observation`,
  `manipulation_point`, the scales and `config.json` loading must come from `contact_lab`, not be
  copied. Today `learning.py` imports `newton_env` at module level, so importing it pulls Newton/warp.
  Ask the colleague for a dependency-light module (numpy only, e.g. `contact_lab.tasks.pivot.deploy`)
  that `learning.py` itself uses. The client pins it by `rev` in a new pixi `sim2real` feature, the
  same way `haptic` pins pyrim (envs without adl-python access stay installable).
- **Code location: `python/fr3_gym/`**, a gym-style real-robot environment (no ROS resources
  needed, like `fr3_haptic`). Two layers:
  - `FR3Env(gymnasium.Env)`, task-agnostic: owns the `Robot`, the fixed-rate clock (`step()`
    publishes, then blocks until the next tick and snapshots the state), state staleness checks,
    the `SafetyMonitor` and `robot.record()`. Action = Cartesian target for `osc_controller`;
    raw observation = a dict of measurements (q, dq, tool pose from FK, flange wrench from
    `O_F_ext_hat_K`, timestamps). `reset()` = go to the start q via JTC, switch to OSC, hold.
  - `Task` plug-ins: `PivotTask` maps raw dict → 30-dim policy obs and action → target with
    `contact_lab.deploy` (`policy_observation`, `next_target`), adds its reset steps (block placed,
    point touch-off), termination and force thresholds. A `ReachTask` replays
    `contact_lab.tasks.reach.reach_programme` (stage 1) on the same env.
  - Same loop as the sim eval: `obs, _ = env.reset(); while not done: obs, r, term, trunc, info =
    env.step(policy(obs))`. Rewards are not computed on the robot (`r = 0`; scoring offline from
    the log with `contact_lab`'s `score()`).
  - Real-robot differences kept explicit: one env (no vectorization), `reset()` may wait for an
    operator (block placed) via `options`, `info` carries timing and abort reason.
  Experiment scripts in `experiments/pivot_sim2real/` from `_template` (one per stage).
- **Camera (RealSense D435f, USB on the mini-PC), block position and tilt.** The USB cable fixes
  the driver on the mini-PC; everything there must stay off the 1 kHz control loop:
  - **Split:** driver (`realsense2_camera`, an optional `camera:=true` launch argument) in
    franka-server, as a hardware driver; the processing node `block_tracker` is research code →
    franka-client colcon package `src/block_perception` (it needs ROS msgs/launch), **run on the
    mini-PC** so only a small pose message crosses the network (raw color+depth at 640×480/30 Hz is
    ~370 Mbit/s). Both run in their own container/process pinned to non-RT cores (`taskset`/
    `cpuset`), lower priority than `ros2_control_node`; acceptance = no change in control-loop
    timing (libfranka `control_command_success_rate`, `tau_rate_limited_pct`) with the camera on.
  - **Output:** `/fr3/perception/block_pose` (PoseStamped, base frame) + tilt, pivot-edge slip and a
    confidence/visible flag (small custom msg in `arm_interfaces`, or PoseStamped + a Float64 array).
    Stamped with the camera capture time (the mini-PC clock = robot driver clock); client↔mini-PC
    clock sync (chrony) needed to compare stamps across machines.
  - **Method (first version):** AprilTag on the block's side (±x) face, camera looking along x so the
    pivot rotation (about the pivot edge, along x) is in the image plane and the fingertip (on the −y
    face) does not occlude it. Depth/plane fit or a learned detector later if tags are not enough.
  - **Extrinsics:** eye-to-hand calibration (tag on the fingertip, robot moved to N poses,
    `FR3Kinematics` for the hand pose) → `T_base_cam` in `configs/perception/camera.yaml`
    (franka-client), published as a static TF.
  - **Uses, in order:** (1) measure the manipulation point at reset (replaces or checks the touch-off;
    training assumes ±5 mm); (2) ground truth for scoring: tilt, slip, success, so `score()` runs
    on real runs; (3) reset checks: block placed within tolerance, block back down; (4) only if the
    colleague trains a policy that observes the block: an obs term, then perception rate (30-90 Hz vs
    50 Hz policy), latency, noise and dropouts must be modelled in sim. The current 30-dim policy
    does not need it, so the camera is not on the safety-critical path.
  - In `fr3_gym`: the raw obs dict gets `block_pose`, `tilt`, `slip`, their stamp and age;
    `PivotTask` uses them at reset and in `info`; a stale camera only fails the episode if a task
    declares the term as a policy input.
- **Logging.** `robot.record()` with extra streams `obs` (30), `action` (3), `target` (3),
  `phase`, `loop_dt`, `policy_ms`, in the same stream names as `contact_lab`'s sim logs so
  `reach_test.py --compare sim <robot run>` and an eval-style compare work on both.

## 3. Work items

### Server (franka-server)
1. Deploy with `osc_controller` from **`feat/osc-contact-limit`** (af122c6, pushed 2026-12-09).
   Server work goes on **`feat/pivot-sim2real`**, branched off it. **To-do (later, not yet): merge
   into server `main`**: `main` is an ancestor, so it fast-forwards (10 commits:
   the `osc_controller` series, contact limiter, `fr3_pose_controller` Ruckig/jog, `osc_pd` fixes);
   it supersedes `feat/osc-damping-ratio` and `osc_ctrl`. `osc_pd_controller` is not used: its YAML
   gains are ignored (`virtual_coupling:` vs `gains:` key), no torque saturation or rate limit,
   target filter applied per message.
2. Matching the sim with `osc_controller`:
   - null-space posture: **already there**, preset only: `nullspace.posture_from_activation: false`,
     `nullspace.posture` = `Q_READY` (its default), `stiffness: 25`, `damping: -1` (critical = 10,
     the sim value);
   - EE point = fingertip: **new `ee_offset` parameter** (decided; the only code change). Today the
     controller uses `franka::Frame::kEndEffector` (the Desk EE). Shift pose and zero Jacobian to
     the offset point (`J_tip = [I, -[R p]x; 0, I] J`), so `task_error` and `osc/ee_state` report the
     fingertip; Desk EE stays at the default hand TCP. The contact limiter uses the norm of
     `O_F_ext_hat_K`, which does not depend on the point;
   - check `inertia_decoupling: true` with Kp 600 on all 6 axes equals Newton's law (Kp in 1/s²).
3. Damping: ζ = 1 (sim) re-triggers the 50-60 Hz limit cycle on the real robot
   (`experiments/benchmarks/osc_controller/FINDINGS.md`); ζ 0.7 fixed it. → Ask for training with
   ζ 0.7, or with ζ randomized in [0.7, 1.0].
4. Safety preset for the pivot (`configs/controllers/osc/pivot.yaml` in franka-client): the
   contact limiter already exists (`contact_limit.*`, live): `max_force` ~25 N (sim nominal push
   < 20 N; default 40); each event counts on `/fr3/osc/contact_limit`, which the client logs and
   treats as a failed episode. `collision.*` thresholds lowered (applied on configure). Error clamp
   `limits.max_position_error` 5 cm ≥ `max_lead` 3 cm, fine.
5. Make sure `franka_robot_state_broadcaster` (external wrench) and the 1 kHz
   `/fr3/franka/joint_states` are available in the launch used (`hw_type:=real`; the docker-compose
   `use_fake_hardware` argument is not declared, so check `hw_type` on the mini-PC).
6. Later, with the colleague: joint friction compensation (FINDINGS.md proposal), since the sim has
   none and the pivot is slow and contact-rich (stick-slip territory).

### Perception (camera)
1. Mount the D435f (fixed, side view along x), USB 3 to the mini-PC; check it enumerates as USB 3.
2. Server (`feat/pivot-sim2real`): `realsense2_camera` in the image/pixi env, optional launch
   argument, CPU pinning; measure control-loop timing with the camera streaming.
3. Client: `src/block_perception` (tag detection → block pose, tilt, slip), extrinsic calibration
   script, `configs/perception/`; recorded in `robot.record()` streams (images optionally, compressed,
   for debugging only).
4. Accuracy check against the touch-off (position) and an inclinometer/known wedges (tilt).

### Client (franka-client)
1. **State at the right rate.** `Robot(namespace="fr3")` reads `/fr3/joint_states`, the 30 Hz merged
   arm+gripper topic. Point the arm state to `/fr3/franka/joint_states` (1 kHz) via `RobotConfig`
   (verify first on the robot with `ros2 topic hz`).
2. **FR3Env raw observation**: fingertip FK (`FR3Kinematics` + tip offset), flange wrench in link7 frame from
   `O_F_ext_hat_K` (rotate base → link7, shift moment from the estimate's reference point to the
   flange; check sign convention: sim gives force *on the hand*), bias zeroing before contact,
   then `contact_lab.deploy.policy_observation`.
3. **FR3Env loop + PivotTask**: 50 Hz loop on a monotonic clock (not `create_rate`), obs → policy → `next_target`
   → `target_pose` publish, all timing logged. Episode = reset → measure point → approach → OSC
   → 8 s → retreat.
4. **SafetyMonitor**: abort on wrench norm > threshold, target outside box, loop overrun
   > 2 periods, stale state (> 20 ms), tilt cmd done; on abort: hold current pose, then retreat
   +z and back to q0. Confirm before motion unless `--yes` (like `fr3`).
5. **Tests without the robot** (the fr3 controllers do not run on fake hardware):
   - replay test: sim rollout log (raw obs dict + actions) → PivotTask obs + policy → same actions;
   - `next_target` parity test against contact_lab;
   - shadow mode on the robot: policy runs, nothing is published, obs ranges compared to sim.

### Colleague (adl-python, training side), to agree on
- Dependency-light deploy module (above); the obs spec frozen with a version number written in
  `config.json` (obs version, scales, q0, tip offset, OSC gains, rates) so the client refuses a
  mismatched policy.
- Confirm the obs normalizer is inside `exported/policy.pt`.
- DR to add before deployment: wrench noise/bias/latency (or train on the `O_F_ext_hat_K`-like
  signal), 1-2 policy-step action latency, OSC damping/stiffness ranges, joint friction, block size
  and manipulation-point offsets, table height if kept variable.
- The table height question (platform vs. retrain).

## 4. Stages (each one an experiment script, go/no-go before the next)

| # | Stage | What it validates | Pass criterion (proposal) |
|---|---|---|---|
| 0 | Setup and calibration: tip, block, table, point touch-off, wrench bias | geometry in base frame | tip offset ±1 mm, point ±2 mm |
| 0b | Camera: extrinsics, block pose vs touch-off, tilt vs wedges; control timing with camera on | perception in base frame, no RT impact | position ±3 mm, tilt ±1°, no change in loop timing |
| 1 | **Go-to-pose (reach) test**: `contact_lab.tasks.reach.reach_programme` on `osc_controller` at 100 Hz targets, compare with `reach_test.py --compare` | OSC match, latency, friction effect | rise time / overshoot within ~20 % of sim; latency measured |
| 2 | Wrench check: press the tip on a scale / known weights, compare `O_F_ext_hat_K`-derived flange wrench with truth | obs force term | bias < 1 N after zeroing; noise level fed back to DR |
| 3 | **Scripted pivot open loop** (`ScriptedPivot` replayed through `next_target`) | the physics (friction, block, table) without the policy | block stands up; camera tilt/slip vs sim |
| 4 | Policy shadow mode (no motion), then policy in free air (no block) | obs pipeline, timing, action ranges | loop jitter < 2 ms, obs in sim ranges |
| 5 | Policy on the block, force limit low, N episodes per condition | sim2real success rate | success (tilt ±5°, slip < 5 cm) vs sim rate |
| 6 | Gap analysis → DR / server fixes → back to 5 | | |

Stages 0-2 and 4 (shadow) do not need the final policy; they can start now with the old
`standup-mujoco` run only for the plumbing (its 21-dim obs needs the block pose, so it is never
run closed loop on the robot).

## 5. Decisions

| # | Question | Decision (2026-12-09) |
|---|---|---|
| 1 | Table height: platform or retrain | deferred |
| 2 | Fingertip EE | `ee_offset` parameter in `osc_controller` |
| 3 | Force sensing | `O_F_ext_hat_K` estimate for now |
| 4 | Server branch | `osc_controller` from `feat/osc-contact-limit`; work on `feat/pivot-sim2real` branched off it (2026-12-09, local, not pushed). Merge into server `main`: later, not now. Do not touch the mini-PC code while others use it |
| 5 | Camera | RealSense D435f on the mini-PC (USB) for block position and tilt; not implemented yet |

Open: where the tracker runs if the mini-PC has no CPU headroom (fallback: compressed depth+color to
the client PC); tag vs. markerless; whether a future policy observes the block.

## 6. Progress

- 2026-12-09, franka-client `feat/pivot-sim2real`:
  - `python/fr3_gym`: `FR3Env`, `Snapshot` from `FrankaRobotState` (flange wrench in the flange
    frame, fingertip from `O_T_EE`·`F_T_EE`⁻¹, works with the Desk EE until `ee_offset` exists),
    `FixedRateClock`, `SafetyMonitor`, `Task`, `ReachTask` (port of contact_lab's reach programme,
    parity test skipped until contact_lab imports without Newton). Offline tests with a fake robot.
  - `Robot.franka_robot_state`: latest `FrankaRobotState` + arrival time.
  - `experiments/pivot_sim2real/reach.py` (stage 1, `--dry-run` = shadow mode) and `analyze.py`
    (loop timing, tracking); runs load in `reach_test.py --compare sim <run>`.
  - `configs/controllers/osc/pivot.yaml`: osc_controller as the sim's FingertipOSC (ζ 0.7, see file).
- To check on the robot first: `O_F_ext_hat_K` sign (`DEFAULT_WRENCH_SIGN`), `franka_robot_state`
  rate, fingertip offset.
- Next: `PivotTask` (needs contact_lab deploy module or a port + parity tests, torch in a pixi
  `sim2real` feature), server `ee_offset` on `feat/pivot-sim2real`, camera.
