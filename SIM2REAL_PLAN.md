# Sim2Real plan: nonprehensile pivot on the FR3

Status: implementation started (2026-12-09): `fr3_gym` core + `ReachTask` (stage 1), camera
(2026-12-11), see §6. **Updated 2026-12-15 to the training code of 2026-12-10** (§1, §7).
franka-client branch `feat/pivot-sim2real`; franka-server `feat/osc-contact-limit` (+ local
`feat/pivot-sim2real`).
Source of the task: adl-python `feat/newton-bristle` at **2e8da63** (2026-12-10):
`contact_lab.tasks.pivot.learning_force` (force-action learner, ablation configs),
`isaaclab_ablation_env.py`, `camera.py` (simulated camera), and the colleague's FR3 deploy folder
`projects/nonprehensile/deploy/` (`pivot_core.py` numpy mirror of the policy interface,
`run_policy.py`, `export_policy.py` → `.npz`, `block_pose.py`, `check_sim_parity.py`,
`sim_counterpart.py`, `config/hardware.yaml`). The policy deployed is the **Stage 4 deploy
policy** (`pivot_core.OBS_TERMS`). Earlier 30-dim / 3-D action interface (a6a349b): obsolete.

## 1. What has to be reproduced on the robot

The Stage 4 deploy policy, as `pivot_core.py` mirrors it (all positions in the **sim frame**: the
robot base frame shifted so the table top is at the policy's `table_top_z`, default 0.30 m):

| Sim (contact_lab @ 2e8da63, `pivot_core`) | Real robot | Where |
|---|---|---|
| Fingertip: sphere r 15 mm, 5 cm past `fr3_hand_tcp` (0.1534 m from the flange) | 3D-printed tip + rubber cover; measure the true offset | hardware |
| Block **randomized per episode**: height 1-5 cm, sides 5-15 cm, mass 0.05-0.30 kg, μ fingertip 0.3-0.8, μ table 0.45-0.8, infeasible blocks redrawn; centre x 0.35-0.55, near face y −0.15..−0.05 (sim frame) | one block (or a few) inside those ranges, size given per run (`size` is a policy input); μ measured | hardware |
| Table top at the policy's `table_top_z` (export meta; 0.30 for older ones); positions shifted into the sim frame, **joint angles not** | measure the real table height; train at it (or raise the block on a platform) so `q` stays in distribution | colleague + hardware |
| Policy 50 Hz. **Action 6-D**: fingertip setpoint step 5 mm × a[:3] (`next_target`: lead ≤ 2 cm per axis, workspace (0.25..0.65, −0.25..0.25, table+0.016..table+0.30)) + **feedforward force** 10 N × a[3:] (max 17.3 N), at the fingertip, linear axes only | `pivot_core.next_target`; force on `/fr3/target_wrench` (`feedforward.wrench: true`), with the moment that makes the net moment about the fingertip zero while the controller tracks the hand TCP (none once `ee_offset` is the fingertip) | client + server preset |
| Inertia-decoupled OSC on the fingertip, Kp 600 1/s² on 6 axes, **critical damping (ζ 1.0)**, null space → `Q_READY` (25 / 10), orientation held, 500 Hz; feedforward force added in N after the decoupled law | `osc_controller` (1 kHz), `pivot.yaml`; same force law (`osc_controller.cpp`: `wrench += ff_wrench` after Λ(...)) | server |
| **Obs 48-D** (`OBS_TERMS`): q (7), 0.1·qd (7), fingertip (3), previous action clipped (6), flange F/T `tanh(F/10 N)`, `tanh(T/1 N m)` (6; force on the robot, flange frame, torque about the flange; sim noise 0.5 N / 0.05 N m), camera: fingertip − block centre (3), block x and y axes (6), tilt (1), block lin. vel. (3), 0.1·ang. vel. (3), block size / 0.15 (3) | `FrankaRobotState` (1 kHz, one message: q, dq, `O_T_EE`, `O_F_ext_hat_K`), **wrench tare** at the start pose, camera → `pivot_core.CameraSampler` | client |
| Simulated camera: a frame every 2nd step (25 Hz), latency up to ~100 ms (drawn per frame), noise 0.5 mm / 0.005 rad; newest arrived frame held; velocities by finite differences between the last two frames over their capture interval | D435f + tags (`arm_client.perception`), capture stamps; the real latency replaces the simulated one; measure the real noise (stage 0b) | client |
| Start: ready pose `Q_READY`, or **low**: fingertip 1-3 cm in front of the near face at push height (half the block height, ≥ r + 1 mm), from the camera's block pose | `move_to_joints(Q_READY)`, OSC, setpoint walked to the low start (no force), tare, then the policy | client |
| Episode 400 steps (8 s). Success: tilt within 10° of 90° for 10 steps; failure: tilt > 135°, pivot-edge slip > 0.10 m (wrong face: sim only) | `pivot_core.EpisodeMonitor` on the camera's pose; camera lost (> ~0.25 s without a frame) aborts | client |
| Policy: numpy `.npz` (`export_policy.py`: normaliser + MLP + metadata incl. `table_top_z`, checked against `policy.pt`) | `pivot_core.Policy`, **no torch on the robot side** | client |

Not in sim, all real: joint friction (zeroed on purpose), wrench estimate bias/latency (sim F/T
is noisy but exact otherwise), command latency, torque rate limit; the camera's real noise
(synthetic estimate 1.7 mm RMS along the camera axis at 1280×720, more than the 0.5 mm trained)
and dropouts. Force: a full 2 cm lead alone commands ~Λ·Kp·e ≈ 4.6·600·0.02 ≈ 55 N, plus up to
17 N feedforward: set the contact limit from the sim's force distribution (§7).

## 2. Architecture

```
 client PC (franka-client)                                 mini-PC (franka-server)
 ┌────────────────────────────────────────────┐            ┌──────────────────────────────┐
 │ adl-python deploy/run_fr3.py (humble env)  │            │ osc_controller  (1 kHz, RT)  │
 │  └ pivot_core + FR3Env (fr3_gym, 50 Hz)    │ target_pose│  Λ(Kp e + Kd ė), posture,    │
 │     raw obs ← Robot state (1 kHz q,dq,     │ ─────────► │  contact limit, Δτ lim,      │
 │                   O_F_ext_hat_K, FK)       │            │  error clamp, collision thr. │
 │            ← block pose / tilt ◄─┐         │ ◄───────── │ joint_states 1 kHz,          │
 │     policy .npz (numpy, CPU)     │         │  state     │ franka_robot_state, ee_state │
 │     next_target (pivot_core)     │         │            ├──────────────────────────────┤
 │     SafetyMonitor, robot.record  │         │ ◄───────── │ realsense2_camera (D435f,USB)│
 │  arm_client.perception: Camera ──┘         │ color JPEG │  color + camera_info only,   │
 │   source: "ros" (mini-PC driver) or        │ +camera_   │  non-RT cores, no processing │
 │           "usb" (D435f on the client)      │  info      └──────────────────────────────┘
 │   → decode → BlockTracker (AprilTag)       │
 └────────────────────────────────────────────┘
```

- **Policy on the client, OSC on the server.** The policy is 50 Hz orchestration, the torque law is
  real time; this follows the repo rule (no torque-level logic in the client). No new message types:
  the client sends the fingertip target as an EE `target_pose` (fixed orientation), which the
  existing `osc_controller` already takes.
- **The pivot code lives in adl-python, the robot code in franka-client** (decided 2026-12-15).
  - adl-python (`projects/nonprehensile/deploy/`, the colleague's folder) owns everything
    pivot-specific: `pivot_core` (observation, `next_target`, `CameraSampler`, `EpisodeMonitor`,
    `Policy`, constants), the sim-frame offset, the episode procedure and the run summaries for
    `sim_counterpart.py`. A new script there (`run_fr3.py`, replacing `run_policy.py`'s
    `Hardware` class) creates `FR3Env` and steps it. `pivot_core` stays the single copy:
    `check_sim_parity.py` checks it against the training env (48-D obs to 1e-4),
    `export_policy.py` checks the `.npz` against `policy.pt`.
  - franka-client exposes `fr3_gym` as a **task-agnostic** robot env and owns no pivot code (no
    copy of `pivot_core`, no import of adl-python project files).
  - **How it runs:** the adl-python script runs in franka-client's `humble` env (ROS 2, `arm_client`,
    `fr3_gym`, numpy/scipy/cv2 are all there; `pivot_core` is numpy only), e.g.
    `pixi run -e humble python external/adl-python/projects/nonprehensile/deploy/run_fr3.py`,
    as `run_policy.py` already does. adl-python gets no ROS env. The `external/adl-python`
    submodule commit records which pivot code ran (the run's `meta.json` also stores it).
  - `contact_lab` itself is never imported on the robot side (its `__init__` imports Newton/warp).
  - The colleague's `run_policy.py` is the reference for the episode procedure (start, tare,
    feedforward moment, retreat, `--check-ft` / `--check-ff`); `run_fr3.py` replaces its robot
    I/O (30 Hz `/fr3/joint_states`, three topics sampled at different times, no stale-state
    checks) with `FR3Env` (one `FrankaRobotState` per tick, safety, logging), and its camera
    (`block_pose.py`, ArUco) with `arm_client.perception` through `FR3Env(camera=...)`.
- **Code location: `python/fr3_gym/`**, a gym-style real-robot environment (no ROS resources
  needed, like `fr3_haptic`). Two layers:
  - `FR3Env(gymnasium.Env)`, task-agnostic: owns the `Robot`, the fixed-rate clock (`step()`
    publishes, then blocks until the next tick and snapshots the state), state staleness checks,
    the `SafetyMonitor` and `robot.record()`. Action = Cartesian target for `osc_controller`;
    raw observation = a dict of measurements (q, dq, tool pose from FK, flange wrench from
    `O_F_ext_hat_K`, timestamps). `reset()` = go to the start q via JTC, switch to OSC, hold.
  - `Task` plug-ins: `ReachTask` replays contact_lab's reach programme (stage 1); a generic
    **`TargetTask`** (passthrough) for external drivers: action = fingertip target in the base
    frame + optional feedforward force (N, at the fingertip); observation = the raw snapshot
    (q, dq, fingertip, tared flange wrench, stamps) + the block (`T_base_block`, capture stamp,
    age). No pivot task in franka-client.
  - `FR3Env` additions (needed by any force-action policy): a feedforward force per step
    (published with the pose on `target_wrench`, moment so the net moment about the fingertip is
    zero, capped, zeroed on abort/close), the wrench tare (mean at rest, subtracted), helpers to
    walk the fingertip to a point without force (start, retreat), `SafetyLimits` set by the
    caller (workspace from the policy), the step's extra log values from the caller.
  - **Interface contract** (`python/fr3_gym/README.md`, kept stable, versioned with the
    package): constructor args, `reset`/`step`/`close`, action layout, observation field names
    and frames, units, logging streams. adl-python tests its script offline against
    `fr3_gym`'s fake robot (`fr3_gym.testing`).
  - Same loop as the sim eval: `obs, _ = env.reset(); while not done: obs, r, term, trunc, info =
    env.step(policy(obs))`. Rewards are not computed on the robot (`r = 0`; scoring offline from
    the log with `contact_lab`'s `score()`).
  - Real-robot differences kept explicit: one env (no vectorization), `reset()` may wait for an
    operator (block placed) via `options`, `info` carries timing and abort reason.
  Experiment scripts in `experiments/pivot_sim2real/` from `_template` (one per stage).
- **Camera (RealSense D435f), block position and tilt: processed on the client** (decided
  2026-12-11). Block position and tilt are **policy inputs**, so the camera is on the policy path.
  - **Split:** all processing is research code in `arm_client.perception` (client). The mini-PC
    only runs the driver, if the camera is plugged in there: `realsense2_camera` behind an optional
    `camera:=true` launch argument (franka-server, later), color + `camera_info` only (no depth,
    no alignment), JPEG through `image_transport` (`.../image_raw/compressed`, ~10-30 Mbit/s vs.
    ~370 Mbit/s for raw color+depth), in its own process pinned to non-RT cores. Keeps the mini-PC
    a plain driver host (decision 4) and its CPU for the control loop; trackers can change and run
    on the client GPU without a deploy; recorded frames can be re-processed offline.
  - **Frame source, chosen in the config:** `ros` (the mini-PC driver above, compressed or raw
    `sensor_msgs`) or `usb` (D435f plugged into the client, `pyrealsense2`, no network, no JPEG,
    lowest latency). Same `Frame` (image, intrinsics, capture stamp) either way, so the detector is
    written and tested against `usb` at a desk and runs unchanged on `ros`. Synthetic and recorded
    frames feed the same detector in the tests.
  - **Threads:** the ROS source has its own node and spin thread (never `Robot`'s single-threaded
    executor: decoding there would starve the 1 kHz state callbacks); the subscription only keeps
    the latest message. One `Camera` worker thread decodes and runs the detector on the newest frame
    (frames that arrive meanwhile are dropped, counted). Readers get the latest result + its age.
  - **Output:** `BlockEstimate`: block pose in the base frame, tilt, pivot-edge slip, visible flag,
    capture stamp, and arrival/processed times (`time.monotonic()`, like `Robot.franka_robot_state`).
    No ROS message for now (the client is the only consumer); publish one later if needed.
  - **Timing:** latency = capture → result, measured on every frame (USB: the RealSense global
    timestamp is host time; ROS: the mini-PC stamp, so chrony between the two machines). Expected
    ~exposure/2 + transfer + (JPEG encode/decode) + detection: tens of ms, i.e. 1-3 policy steps.
    The policy sees the block terms held from the last frame (30 or 60 Hz vs 50 Hz): rate, latency,
    noise and dropouts are measured at stage 0b and must be modelled in sim (colleague).
  - **Method (first version, implemented):** two tags (family is a setting, default `tag36h11`)
    on the block's +x face, camera looking along −x so the pivot rotation (about the pivot edge,
    along x) is in the image plane and the fingertip (on the −y face) does not occlude them. All
    visible tags in one PnP (IPPE, LM-refined); planar ambiguity resolved by the previous
    orientation (or "lying flat" at the start); poses worse than 2 px RMS rejected. Then
    contact_lab's own formulas for `tilt` and the pivot edge. Depth/plane fit or a learned detector
    later if tags are not enough.
  - **Extrinsics:** eye-to-hand calibration (tag on the hand, robot moved to N poses,
    `Robot.fk()` for the hand pose; `cv2.calibrateHandEye` then least squares on the corner
    reprojection error) → `T_base_cam` in `configs/perception/extrinsics.yaml` (`calibrated:
    true`). `make_block_camera()` refuses uncalibrated extrinsics unless told otherwise.
  - **Uses:** (1) **policy obs**: block position and tilt every step; (2) measure the manipulation
    point at reset (replaces or checks the touch-off; training assumes ±5 mm); (3) ground truth for
    scoring: tilt, slip, success, so `score()` runs on real runs; (4) reset checks: block placed
    within tolerance, block back down.
  - In `fr3_gym`: the raw obs dict gets `block_pose`, `tilt`, `slip`, `block_visible`, their
    capture stamp and age. Since they are policy inputs, the `SafetyMonitor` treats a stale or lost
    block like stale robot state: hold, then abort the episode (threshold: a few frame periods,
    tuned at stage 0b, matched to the dropouts modelled in sim).
- **Camera assumptions (2026-12-11, written while the user was away; check each one).** All are
  settings in `configs/perception/` unless noted.
  1. *Block*: frame as contact_lab's (centre, x depth across the push, y width along the push,
     z up), pushed on −y, pivoting on the bottom +y edge (`block.yaml`). **The 20×10×5 cm block in
     `block.yaml` is outside the new training range (sides 5-15 cm, height 1-5 cm): to be replaced
     by the real block (§7); the tags must fit its side face.**
  2. *Camera placement:* fixed, beyond the block on the +x side (far from the robot), looking back
     along −x at the block's +x face, 0.45-0.65 m away, ~10 cm above it. The repo's
     `extrinsics.yaml` is a guess (eye at (1.10, 0, 0.45), looking at the block),
     `calibrated: false`, until `calibrate_camera.py` runs.
  3. *Tags:* `tag36h11`, 30 mm black square (+ 1-cell white margin = 37.5 mm, fits the 5 cm
     face), ids 0 and 1 centred in height at y = ∓5 cm on the +x face, printed upright (tag "up"
     = block +z). Family, size, ids, positions and faces are settings; any number of tags, on any
     face.
  4. *Calibration tag:* id 10, 40 mm, same family, rigidly on the hand, facing the camera at the
     home orientation; block off the table; poses ±8 cm / ±25° around (0.50, 0, 0.45)
     (`calibrate_camera.py` parameters).
  5. *Image:* color 1280×720 at 30 fps (`camera.yaml`); factory intrinsics trusted (RealSense /
     `camera_info`), no own intrinsic calibration. Synthetic accuracy at 0.65 m, two 30 mm tags:
     640×480 → 4.3 mm / 0.44° RMS, 1280×720 → 1.7 mm / 0.06° (0.45 m: 1.1 mm at 640×480).
     The error is mostly along the optical axis (base x).
  6. *No filtering:* the raw per-frame estimate; between frames and through dropouts the last
     visible value is held (zero-order hold) and its age grows. The sim models rate, latency,
     noise and dropouts instead (numbers from `check_camera.py`).
  7. *Slip reference:* the pivot edge measured at reset (block at rest), not the nominal
     `pivot_y`; `FR3Env(pivot_y=...)` fixes it instead.
  8. *Quaternion sign:* `qw >= 0` (the sim's block starts at identity and turns < 180°).
  9. *Staleness:* `SafetyLimits.max_block_age` = 0.15 s (30 Hz: ~2 lost frames) aborts a task
     that observes the block.
  10. *Clocks:* the RealSense global timestamp (USB) is on the host clock (verify on the device:
      `latency` should be 20-60 ms, not huge or negative); ROS source: chrony between the PCs.
  11. *Tilt is relative to the base frame*, not the table: a table that is not level gives a
      tilt offset at rest; check at stage 0b (block flat → tilt ≈ 0).
  12. *Policy terms* (superseded 2026-12-15: the Stage 4 terms are fingertip − block centre,
      block x/y axes, tilt, finite-difference velocities, size; built by `pivot_core` from the
      tracker's `T_base_block` and capture stamp). Earlier: the policy will observe the block terms the critic has today
      (`block_pos`, `block_quat`, `tilt`; `fingertip − block_pos`): `fr3_gym.raw_observation()`
      gives every one of contact_lab's `observe()` block keys, the colleague chooses.
  13. *OpenCV threads = 4* (`camera.yaml`): OpenCV's default (one per core) made detection
      22 ms instead of 2.5 ms per 1280×720 frame on the 32-core client.
- **Logging.** `robot.record()` with the streams `action` (`target`, policy action 6, force sent)
  and `obs` (48-D policy obs, raw measurements, camera terms, timing), in the same stream names as `contact_lab`'s sim logs so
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
3. Damping: training is critical (ζ 1.0, also in the colleague's `hardware.yaml`); ζ 1.0
   re-triggered the 50-60 Hz limit cycle on this robot (`experiments/benchmarks/osc_controller/FINDINGS.md`),
   ζ 0.7 fixed it; `pivot.yaml` has 0.7. **Open (§7).**
4. Safety preset for the pivot (`configs/controllers/osc/pivot.yaml` in franka-client):
   **`feedforward.wrench: true`** (the policy's force action; today false, so it would be dropped);
   the contact limiter already exists (`contact_limit.*`, live): `max_force` from the sim's
   force distribution (a 2 cm lead alone ≈ 55 N; 25 N in the preset is a guess that may clip
   the policy); each event counts on `/fr3/osc/contact_limit`, which the client logs and
   treats as a failed episode. `collision.*` thresholds lowered (applied on configure). Error clamp
   `limits.max_position_error` 5 cm ≥ `max_lead` 3 cm, fine.
5. Make sure `franka_robot_state_broadcaster` (external wrench) and the 1 kHz
   `/fr3/franka/joint_states` are available in the launch used (`hw_type:=real`; the docker-compose
   `use_fake_hardware` argument is not declared, so check `hw_type` on the mini-PC).
6. Later, with the colleague: joint friction compensation (FINDINGS.md proposal), since the sim has
   none and the pivot is slow and contact-rich (stick-slip territory).

### Perception (camera)
Client side first (2026-12-11); the server driver comes later. ✓ = done (offline tests only).
1. ✓ Client: `arm_client.perception`: `Frame`/`Intrinsics`, frame sources `usb` (`pyrealsense2`)
   and `ros` (`sensor_msgs` Image/CompressedImage + CameraInfo, own node and thread), `Camera`
   (worker thread, latest result + age, frame/drop/latency counters), `configs/perception/camera.yaml`.
2. ✓ Client: `TagDetector` (family is a setting) → `BlockTracker`: tags → block pose in the base
   frame, contact_lab's tilt, pivot edge (`block.yaml`); tests on synthetic rendered tags
   (`perception.synthetic`), parity with contact_lab's `tilt_and_slip` formula.
3. ✓ Client: eye-to-hand calibration (`perception.calibration`,
   `experiments/pivot_sim2real/calibrate_camera.py`, re-solve offline with `--from-file`) →
   `extrinsics.yaml`; live preview `fr3 camera --block` (tags, box, axes, pose, tilt, rate, latency).
4. ✓ Client: `fr3_gym`: `FR3Env(camera=...)` → `snapshot.block` (`BlockReader`: held values, age,
   slip reference at reset), `Task.observes_block`, `SafetyMonitor.check_block`,
   `raw_observation()` (contact_lab `observe()` names), block terms in the `obs` log stream;
   `sample_logger` logs every frame to a `camera` stream (`reach.py --camera`). Images are not
   recorded yet (add if offline re-processing is needed).
5. Mount the D435f (fixed, beyond the block on +x, looking back along −x), USB 3 (check it
   enumerates as USB 3); print and glue the tags (block.yaml), measure their printed size.
6. Stage 0b on the robot: `fr3 camera --block` (tags seen, 1280×720 at 30 Hz, latency sane),
   `calibrate_camera.py` (target < 1 px RMS), `check_camera.py` static (noise, dropouts, latency
   → the sim's camera model), block position vs. touch-off, tilt on known wedges, tilt ≈ 0 flat.
7. Server (later, `feat/pivot-sim2real`): `realsense2_camera` in the image/pixi env, optional
   launch argument, color + compressed only, CPU pinning; measure control-loop timing and the
   client's `joint_states` rate/jitter with the camera streaming.

### Client (franka-client): `fr3_gym`, task-agnostic
1. **State at the right rate.** ✓ `fr3_gym` reads `FrankaRobotState` (1 kHz, one message). The
   rest of `Robot` still reads the 30 Hz `/fr3/joint_states` (fine for non-policy use).
2. ✓ `FR3Env` raw observation: fingertip, flange wrench (flange frame, about the flange) from
   `O_F_ext_hat_K`; ✓ block from `arm_client.perception` (held value + age).
   **To add:** wrench tare at the start pose (`run_policy.py`: 1 s mean, subtracted); the block
   pose as `T_base_block` + capture stamp (what `CameraSampler` needs for its finite differences).
3. **`TargetTask`** (passthrough) and the **force action**: setpoint + feedforward force per
   step (cap 17.4 N, moment about the fingertip zero), zero force on abort/close.
4. **Motion helpers:** walk the fingertip to a point at a set speed without force (low start,
   retreat: back 3 cm, up 10 cm); `SafetyLimits` from the caller (policy workspace), not a
   fixed z.
5. **Checks** in `fr3_gym` (robot-side, task-agnostic): `check_ft` (press the tip down: base z
   force negative, flange-frame F/T changes), `check_ff` (+5 N along y in free air moves the tip
   ~+1.8 mm: sign and magnitude of the force law); `fr3` CLI or experiment scripts.
6. **Interface contract + fake robot export** (`fr3_gym.testing.FakeRobot`, fake camera) so
   adl-python can run its script offline; tests for the force/moment sent and the tare.
7. **pixi:** a task to run the adl-python deploy script from the submodule
   (`pixi run -e humble pivot -- …`), so the command and the code's commit are fixed.

### adl-python (`projects/nonprehensile/deploy/`, colleague or us on a branch)
1. **`run_fr3.py`**: `FR3Env(robot, TargetTask, camera=make_block_camera(), limits=...)`; per
   step: snapshot → sim frame (`set_table_z(policy.meta["table_top_z"])`) →
   `CameraSampler` (block pose + capture stamp) → `pivot_core.observation` → `Policy` →
   `next_target` + `FORCE_SCALE·a[3:]` → back to the base frame → `env.step`; `EpisodeMonitor`;
   start ready or low, tare, retreat; `--dry-run`, `--no-camera`, `--check-ft`, `--check-ff`;
   the 48-D obs, action and camera terms logged through `FR3Env`'s step log values.
2. Results per run as `summary.json` + `meta.json` (block size, mass, measured start, sim
   offset, adl-python commit, policy file) for `sim_counterpart.py`.
3. Offline test with `fr3_gym.testing` (obs equals `pivot_core.observation`; replay of a sim
   rollout → same actions).
4. `run_policy.py` and `block_pose.py` retired once `run_fr3.py` works (the colleague decides).

### Colleague (adl-python, training side), to agree on
- The deploy path above (`run_fr3.py` on `FR3Env`, camera from `arm_client.perception`: two
  AprilTag tag36h11 on the block's side face, replacing the ArUco marker of `block_pose.py`).
- The damping (§7): train with ζ 0.7, or ζ randomized in [0.7, 1.0].
- The camera model with the stage 0b numbers (`check_camera.py`): our rate (30 Hz), latency,
  noise (synthetic 1.7 mm along the camera axis vs 0.5 mm trained), dropouts.
- The wrench estimate: bias after tare, noise, latency of `O_F_ext_hat_K` (stage 2), vs the
  trained 0.5 N / 0.05 N m.
- The table height of our setup (policy `table_top_z`), once measured.
- The force distribution of sim episodes (peak contact force per episode) for the contact limit.
- Joint friction and command latency in training (still none).

## 4. Stages (each one an experiment script, go/no-go before the next)

| # | Stage | What it validates | Pass criterion (proposal) |
|---|---|---|---|
| 0 | Setup and calibration: tip, block, table, point touch-off, wrench bias | geometry in base frame | tip offset ±1 mm, point ±2 mm |
| 0b | Camera: extrinsics, block pose vs touch-off, tilt vs wedges; latency and dropouts; control timing with camera on | perception in base frame, its timing, no RT impact | position ±3 mm, tilt ±1°, latency and dropout rate measured (sim model), no change in loop timing |
| 1 | **Go-to-pose (reach) test**: `contact_lab.tasks.reach.reach_programme` on `osc_controller` at 100 Hz targets, compare with `reach_test.py --compare` | OSC match, latency, friction effect | rise time / overshoot within ~20 % of sim; latency measured |
| 2 | Wrench and force checks: `check_ft` (sign/frame), press the tip on a scale / known weights vs the flange wrench; `check_ff` (+5 N in free air) | obs F/T term; feedforward force law | bias < 1 N after tare; noise fed back to DR; check_ff within 0.4-2.5× of the model |
| 3 | **Scripted pivot open loop** (`ScriptedPivot` replayed through `next_target`; optional with the new force action) | the physics (friction, block, table) without the policy | block stands up; camera tilt/slip vs sim |
| 4 | Policy shadow mode (no motion), then policy in free air (no block) | obs pipeline, timing, action ranges | loop jitter < 2 ms, obs in sim ranges |
| 5 | Policy on the block, N episodes per block / start; `sim_counterpart.py` per run | sim2real success rate | success (tilt within 10° of 90° held 10 steps, slip < 0.10 m) vs the counterpart's sim rate |
| 6 | Gap analysis → DR / server fixes → back to 5 | | |

Stages 0-2 and 4 (shadow) do not need a final policy; stage 4 can use any Stage 4 export
(e.g. `bristle-s0.npz`) in shadow mode.

## 5. Decisions

| # | Question | Decision (2026-12-09) |
|---|---|---|
| 1 | Table height: platform or retrain | deferred; the policy now records `table_top_z` and positions are shifted into the sim frame; joints still need a matching height (§7) |
| 2 | Fingertip EE | `ee_offset` parameter in `osc_controller` |
| 3 | Force sensing | `O_F_ext_hat_K` estimate for now |
| 4 | Server branch | `osc_controller` from `feat/osc-contact-limit`; work on `feat/pivot-sim2real` branched off it (2026-12-09, local, not pushed). Merge into server `main`: later, not now. Do not touch the mini-PC code while others use it |
| 5 | Camera | RealSense D435f for block position and tilt |
| 6 | Camera processing (2026-12-11) | on the client (`arm_client.perception`); frame source `ros` (driver on the mini-PC, compressed color) or `usb` (camera on the client), chosen in the config |
| 7 | Block in the policy obs (2026-12-11) | yes: block position and tilt are policy inputs; the camera is on the policy path (staleness → abort) |
| 8 | Where the policy runs (2026-12-15) | an adl-python script (`projects/nonprehensile/deploy/run_fr3.py`) with `pivot_core` steps `fr3_gym.FR3Env`, run in franka-client's `humble` env; franka-client has no pivot code and imports no adl-python project files; adl-python gets no ROS env |
| 9 | Camera for the policy (2026-12-15) | `arm_client.perception` through `FR3Env(camera=...)` (staleness, logging), not `block_pose.py` |

Open: where the camera is plugged in for the policy runs (client USB has the lowest latency; the
mini-PC if the cable/placement requires it); tag vs. markerless; which block terms and how the
camera is modelled in training.

## 6. Progress

- 2026-12-09, franka-client `feat/pivot-sim2real`:
  - `python/fr3_gym`: `FR3Env`, `Snapshot` from `FrankaRobotState` (flange wrench in the flange
    frame, fingertip from `O_T_EE`·`F_T_EE`⁻¹, works with the Desk EE until `ee_offset` exists),
    `FixedRateClock`, `SafetyMonitor`, `Task`, `ReachTask` (port of contact_lab's reach programme,
    parity test skipped until contact_lab imports without Newton). Offline tests with a fake robot.
  - `Robot.franka_robot_state`: latest `FrankaRobotState` + arrival time.
  - `experiments/pivot_sim2real/reach.py` (stage 1, `--dry-run` = shadow mode) and `analyze.py`
    (loop timing, tracking); runs load in `reach_test.py --compare sim <run>`.
  - `configs/controllers/osc/pivot.yaml`: osc_controller as the sim's FingertipOSC (ζ 0.7, see file);
    since 2026-12-18 also the joint friction compensation, identified values at scale 1.0
    (experiments/reach_sim2real/PLAN.md §4), on.
- 2026-12-11, franka-client `feat/pivot-sim2real`, camera (perception item 1):
  - `arm_client.perception`: `Frame`/`Intrinsics`, sources `RealSenseSource` (`usb`, pyrealsense2
    added to the humble env) and `RosImageSource` (`ros`, compressed or raw + CameraInfo, own node
    and spin thread, decode in the reader), `Camera` (worker thread, detector hook, latest sample +
    age, rate/latency/drop stats), `CameraConfig` from `configs/perception/camera.yaml`.
  - `fr3 camera [--source usb|ros] [--no-window]`: live preview + rate/latency, no robot needed.
  - Tests without a camera (`src/arm_client/test/test_perception.py`, incl. an in-process ROS
    round trip). Not yet run on a real D435f.
  - Then the processing (perception items 2-4, user away, assumptions in §2 "Camera
    assumptions"): `TagDetector` (family setting), `BlockTracker` (multi-tag PnP, contact_lab's
    tilt/edge), `calibration` + `calibrate_camera.py`, `check_camera.py` (stage 0b numbers),
    `fr3 camera --block`, `fr3_gym` block integration (`FR3Env(camera=)`, `observes_block`,
    `raw_observation`, staleness abort, logs), `reach.py --camera`. Synthetic accuracy and
    timing in the assumptions; tests: `test_perception_block.py`, `fr3_gym/tests/test_block.py`.
  - Not run on a real camera or robot yet. Next: perception items 5-6 (mount, tags, stage 0b).
- To check on the robot first: `O_F_ext_hat_K` sign (`DEFAULT_WRENCH_SIGN`), `franka_robot_state`
  rate, fingertip offset.
- 2026-12-15: plan checked against the training code of 2026-12-10 (2e8da63): §1-§5 updated,
  §7 added; nothing on the robot side changed yet.
- 2026-12-15 (later): deploy path changed: the pivot script lives in adl-python and drives
  `FR3Env` (decisions 8, 9); no `PivotTask` / `pivot_core` copy in franka-client.
- 2026-12-15: `fr3_gym` side done, offline tests only (35 pass): `TargetTask`, `Command` with
  feedforward force (zero moment about the fingertip, capped, zeroed at every episode end),
  `tare`, `move_to_start` / `move_fingertip` / `reset(in_place)` / `end_episode`, `step(log=)`,
  `fr3_gym.checks` (`check_ft`, `check_ff`), `fr3_gym.testing`, interface contract
  `python/fr3_gym/README.md`; `pivot.yaml` `feedforward.wrench: true`. Client items 1-6 ✓
  (offline); 7 (pixi task) waits for `run_fr3.py`.
- 2026-12-15: `run_fr3.py` written on adl-python `feat/real` (83785b7), offline tests only
  (`test_run_fr3.py`, 6 pass on `fr3_gym.testing`): run_policy.py's procedure and outputs on
  `FR3Env` + `TargetTask`, block from `arm_client.perception` (size from the block config),
  config `deploy/config/fr3.yaml`. Run from franka-client:
  `pixi run -e humble python <adl-python>/projects/nonprehensile/deploy/run_fr3.py --check-ft`
  (then `--check-ff`, `--dry-run`, episodes). Tests: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pixi run -e
  humble python -m pytest <adl-python>/projects/nonprehensile/deploy/test_run_fr3.py`.
- Next: on the robot: `--check-ft`, `--check-ff` (stage 2), camera stage 0b (calibration, real
  block in `block.yaml`), `--dry-run` (stage 4), table height in `fr3.yaml`; server `ee_offset`.

## 7. Open after the 2026-12-10 training update

1. **Damping.** Training ζ 1.0; ζ 1.0 caused the 50-60 Hz limit cycle on this robot, 0.7 fixed it.
   Retrain at 0.7 (or randomized 0.7-1.0), or try 1.0 on the robot at stage 1 and watch
   `tau_rate_limited_pct`.
2. **Real block.** Size and mass inside the training ranges (sides 5-15 cm, height 1-5 cm,
   0.05-0.30 kg), feasible for the measured μ (`feasibility_margin` ≥ 0:
   `height / width ≥ (1 − μ_table μ_finger) / (2 μ_table)`, width along the push). Then
   `block.yaml` and the tag layout (a 30 mm tag needs a side face of ~4 cm or more).
3. **Table height** of the setup in the base frame → the policy's `table_top_z` (or a platform).
4. **Contact limit** from the sim's per-episode peak force.
5. **Camera noise** trained (0.5 mm) vs measured (stage 0b; synthetic 1.7 mm at 1280×720).
