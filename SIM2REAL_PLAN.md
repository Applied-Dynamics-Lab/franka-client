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
| Obs (to add, 2026-12-11): block position and tilt, exact and fresh every policy step | camera (D435f) + AprilTag: 30-60 Hz, tens of ms old, noisy, can drop out | client (`arm_client.perception`) |

Not in sim today, all real: joint friction (zeroed on purpose), wrench noise/bias/latency (sim
wrench is exact and taken at the fingertip centre), command/obs latency, torque rate limit, and
for the block terms: camera rate, latency, noise and dropouts (occlusion by the fingertip). Seeds
peaked at 5-120 N push force in sim, so force limiting on the robot is required.

## 2. Architecture

```
 client PC (franka-client)                                 mini-PC (franka-server)
 ┌────────────────────────────────────────────┐            ┌──────────────────────────────┐
 │ experiments/pivot_sim2real/run.py          │            │ osc_controller  (1 kHz, RT)  │
 │  └ fr3_gym: FR3Env + PivotTask (50 Hz)     │ target_pose│  Λ(Kp e + Kd ė), posture,    │
 │     raw obs ← Robot state (1 kHz q,dq,     │ ─────────► │  contact limit, Δτ lim,      │
 │                   O_F_ext_hat_K, FK)       │            │  error clamp, collision thr. │
 │            ← block pose / tilt ◄─┐         │ ◄───────── │ joint_states 1 kHz,          │
 │     policy.pt (torch.jit, CPU)   │         │  state     │ franka_robot_state, ee_state │
 │     next_target (contact_lab)    │         │            ├──────────────────────────────┤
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
  - **Method (first version):** AprilTag (36h11, official `apriltag` library: 10x more exact corners
    than `cv2.aruco`, DETECTOR_PLAN.md; pose from `solvePnP` IPPE) on the
    block's side (±x) face, camera looking along x so the pivot rotation (about the pivot edge,
    along x) is in the image plane and the fingertip (on the −y face) does not occlude it.
    Depth/plane fit or a learned detector later if tags are not enough.
  - **Extrinsics:** eye-to-hand calibration (tag on the fingertip, robot moved to N poses,
    the robot's FK for the hand pose) → `T_base_cam` in `configs/perception/calibration.yaml`
    (`fr3 calibrate extrinsics`, ChArUco board on the hand; intrinsics first: `fr3 calibrate intrinsics`).
  - **Uses:** (1) **policy obs**: block position and tilt every step; (2) measure the manipulation
    point at reset (replaces or checks the touch-off; training assumes ±5 mm); (3) ground truth for
    scoring: tilt, slip, success, so `score()` runs on real runs; (4) reset checks: block placed
    within tolerance, block back down.
  - In `fr3_gym`: the raw obs dict gets `block_pose`, `tilt`, `slip`, `block_visible`, their
    capture stamp and age. Since they are policy inputs, the `SafetyMonitor` treats a stale or lost
    block like stale robot state: hold, then abort the episode (threshold: a few frame periods,
    tuned at stage 0b, matched to the dropouts modelled in sim).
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
Client side first (2026-12-11); the server driver comes later.
1. Client: `arm_client.perception`: `Frame`/`Intrinsics`, frame sources `usb` (`pyrealsense2`) and
   `ros` (`sensor_msgs` Image/CompressedImage + CameraInfo, own node and thread), `Camera` (worker
   thread, latest result + age, frame/drop/latency counters), config in `configs/perception/`.
2. Client: tag detector: done (2026-12-14, DETECTOR_PLAN.md): `make_detector()` pipeline,
   AprilTag 36h11 → marker poses with an ambiguity score; tests on synthetic rendered tags.
   `BlockTracker`: done (2026-12-15): tag → block pose and tilt in the base frame. Missing: slip (needs
   the pivot edge and a reference pose). Test checklist: `experiments/pivot_sim2real/CAMERA_TEST.md`.
3. Client: calibration and preview: done (2026-12-14): `fr3 calibrate intrinsics` (ChArUco; D435
   640x480 calibrated, rms 0.40 px), `fr3 calibrate extrinsics` → `T_base_cam` in
   `configs/perception/calibration.yaml` (not yet run on the robot); `fr3 camera --detect`.
4. Client: `fr3_gym` raw obs terms + staleness in `SafetyMonitor`; recorded in `robot.record()`
   streams (`block` stream always; images optionally, compressed, for re-processing).
5. Mount the D435f (fixed, side view along x), USB 3 (check it enumerates as USB 3).
6. Server (later, `feat/pivot-sim2real`): `realsense2_camera` in the image/pixi env, optional
   launch argument, color + compressed only, CPU pinning; measure control-loop timing and the
   client's `joint_states` rate/jitter with the camera streaming.
7. Accuracy and timing check (stage 0b): position vs. touch-off, tilt vs. inclinometer/known wedges,
   capture → result latency and dropout rate for both sources.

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
- Block terms in the obs (2026-12-11): which ones (position, tilt, slip?), frame and scaling, and
  the camera model in training: hold at the camera rate (30/60 Hz), latency of 1-3 policy steps,
  noise and dropouts from the stage 0b measurements.

## 4. Stages (each one an experiment script, go/no-go before the next)

| # | Stage | What it validates | Pass criterion (proposal) |
|---|---|---|---|
| 0 | Setup and calibration: tip, block, table, point touch-off, wrench bias | geometry in base frame | tip offset ±1 mm, point ±2 mm |
| 0b | Camera: extrinsics, block pose vs touch-off, tilt vs wedges; latency and dropouts; control timing with camera on | perception in base frame, its timing, no RT impact | position ±3 mm, tilt ±1°, latency and dropout rate measured (sim model), no change in loop timing |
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
| 5 | Camera | RealSense D435f for block position and tilt |
| 6 | Camera processing (2026-12-11) | on the client (`arm_client.perception`); frame source `ros` (driver on the mini-PC, compressed color) or `usb` (camera on the client), chosen in the config |
| 7 | Block in the policy obs (2026-12-11) | yes: block position and tilt are policy inputs; the camera is on the policy path (staleness → abort) |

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
  - `configs/controllers/osc/pivot.yaml`: osc_controller as the sim's FingertipOSC (ζ 0.7, see file).
- 2026-12-11, franka-client `feat/pivot-sim2real`, camera (perception item 1):
  - `arm_client.perception`: `Frame`/`Intrinsics`, sources `RealSenseSource` (`usb`, pyrealsense2
    added to the humble env) and `RosImageSource` (`ros`, compressed or raw + CameraInfo, own node
    and spin thread, decode in the reader), `Camera` (worker thread, detector hook, latest sample +
    age, rate/latency/drop stats), `CameraConfig` from `configs/perception/camera.yaml`.
  - `fr3 camera [--source usb|ros] [--no-window]`: live preview + rate/latency, no robot needed.
  - Tests without a camera (`src/arm_client/test/test_perception.py`, incl. an in-process ROS
    round trip). Not yet run on a real D435f.
  - Next: tag detector + `BlockTracker` (item 2), on `usb` at a desk.
- To check on the robot first: `O_F_ext_hat_K` sign (`DEFAULT_WRENCH_SIGN`), `franka_robot_state`
  rate, fingertip offset.
- Next: `PivotTask` (needs contact_lab deploy module or a port + parity tests, torch in a pixi
  `sim2real` feature), server `ee_offset` on `feat/pivot-sim2real`, camera (tag detector, then
  extrinsics and the `fr3_gym` block terms).
