# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Test

Uses [Pixi](https://pixi.sh) for environment and task management. All commands must run inside the `humble` environment.

```bash
# First-time setup
pixi install
pixi run setup-colcon

# Build
pixi run -e humble build

# Test (depends on build)
pixi run -e humble test

# Smoke test installation
pixi run -e humble test-install

# Generate VS Code env file (for debugger)
pixi run gen-vscode-env
```

Build artifacts go to `build_humble/` and `install_humble/`. Tests use pytest via `colcon test --python-testing pytest`; test files live in `src/*/test/`.

The pixi environment auto-sources `install_humble/setup.sh` on activation ([scripts/activate_overlay.sh](scripts/activate_overlay.sh), POSIX so it works from bash and zsh), so no manual `source` is needed. A package newly added by a build is only visible in a fresh `pixi run` / `pixi shell`.

To run a single test file directly:
```bash
pixi run -e humble pytest src/<package>/test/test_foo.py
```

Tests for the python-only package in `python/` (`fr3_haptic`): `pixi run -e haptic test-py` (the `haptic` env needs access to the private adl-python repo). The `adl-python` packages are tested in their own repo.

## Architecture

**Two-repository system:**
- **franka-server** (separate repo, mini-PC): real-time ROS2 C++ controllers, libfranka interface, hardware drivers. Never edit server-side controller logic here.
- **franka-client** (this repo): high-level Python client API for research workflows — control, planning, teleoperation, experiment pipelines.

**Keep all real-time loops and torque-level logic in franka-server. Keep all orchestration, planning, and research workflow code in arm_client.**

## Key Source Files

| File | Role |
|------|------|
| [src/arm_client/arm_client/robot.py](src/arm_client/arm_client/robot.py) | Primary `Robot` class — state I/O, controller switching, trajectory planning/execution, teleop helpers |
| [src/arm_client/arm_client/cli.py](src/arm_client/arm_client/cli.py) | `fr3` command line |
| [src/arm_client/arm_client/recording.py](src/arm_client/arm_client/recording.py) | `Recording`: topics → MCAP run via `experiment_logger`; `ProcessRecording`: the same in a separate process (`recorder_process.py`) |
| [src/arm_client/arm_client/planning/kinematics.py](src/arm_client/arm_client/planning/kinematics.py) | `FR3Kinematics`: FK, single-pose IK, joint limits (no ROS) |
| [src/arm_client/arm_client/perception/](src/arm_client/arm_client/perception/) | Camera input processed on the client: frame source `usb` (RealSense, pyrealsense2) or `ros` (image topics), `Camera` worker thread + detector, `TagDetector` (family is a setting), `BlockTracker` (block pose, contact_lab's tilt/edge), eye-to-hand `calibration`, `make_block_camera()`; configs `configs/perception/{camera,block,extrinsics}.yaml` |
| [src/arm_client/arm_client/robot_config.py](src/arm_client/arm_client/robot_config.py) | FR3 defaults: joint names, home config, topics, IK/planner weights/limits |
| [src/arm_client/arm_client/control/controller_switcher.py](src/arm_client/arm_client/control/controller_switcher.py) | controller_manager service client (load/configure/list/switch) |
| [src/arm_client/arm_client/control/joint_trajectory_controller_client.py](src/arm_client/arm_client/control/joint_trajectory_controller_client.py) | `FollowJointTrajectory` action and joint trajectory topic publishing |
| [src/arm_client/arm_client/planning/ik_pyroki.py](src/arm_client/arm_client/planning/ik_pyroki.py) | Sequential dense IK and online planning via PyRoki + JAX/jaxls |
| [configs/controllers/](configs/controllers/) | Runtime parameter YAMLs for `osc`, `joint_space`, `fr3_pose`, `crisp` controllers (`osc_pd`: archived controller) |

## ROS2 Packages in `src/`

- **arm_client** — main user-facing Python API
- **arm_interfaces** — ROS2 message/service/action definitions (ament_cmake)
- **acoustic_sensing** — TCP bridge for BeagleBone acoustic sensing
- **adg_ros2_utils** — general ROS2 utilities
- **robot_tasks** — task automation and experiment pipelines
- **robot_arm/franka_rim** — Reduced Interface Model computation for FR3

## Python-only Packages

Plain Python packages (no `package.xml`), installed into the pixi env as editable `[pypi-dependencies]` — not built by colcon.

In `python/`:

- **fr3_haptic** — haptic teleoperation of the real FR3 (`haptic` env only); imports `arm_client`/`rclpy`, so it needs the colcon overlay sourced. Entry points: `fr3_teleop` (run), `fr3_plot` (figures of a saved run)
- **fr3_gym** — the real FR3 as a gymnasium env for sim-trained policies (`humble` env): `FR3Env` (fixed-rate loop, state from one `FrankaRobotState`, safety, `action`/`obs` streams as contact_lab's sim runs, feedforward force with zero moment about the fingertip, `tare`, `move_to_start` / `move_fingertip` / `reset(options={"in_place": True})` / `end_episode`) + `Task` plug-ins (`ReachTask`; `TargetTask` passthrough for policy code that lives elsewhere: the pivot script is in adl-python and runs in this env). `FR3Env(camera=make_block_camera())` puts the block in `snapshot.block` (held values + age; `Task.observes_block` → staleness abort). Interface contract: [python/fr3_gym/README.md](python/fr3_gym/README.md); fakes for offline use: `fr3_gym.testing`; force checks: `fr3_gym.checks`. Plan: [SIM2REAL_PLAN.md](SIM2REAL_PLAN.md). Tests without a robot: `pixi run -e humble test-gym`
- **fr3_viz** — replays of runs in Rerun (`humble` env): any `experiment_logger` run → `.rrd`, one layout built from the logged stream/column names (fr3_gym conventions: robot in 3D from the joints, target/fingertip, force, block, timing; unknown columns get their own tabs), no per-task viewer code. Metrics: generic ones from the conventions, task ones from `fr3_gym.tasks.TASK_METRICS` (defined next to the task, plain numpy) or the run's `summary.json`. `pixi run -e humble viz` serves an index of the runs under `$FRANKA_DATA_DIR` (each user's data folder; relative paths resolved there; unset: `experiments/` and `data/`; cached in `<run>/.fr3_viz/`; a busy port prints the command with free ones) with replays in Rerun's web viewer; `fr3-viz view RUN` opens the desktop viewer. [python/fr3_viz/README.md](python/fr3_viz/README.md), user guide [docs/packages/fr3-viz.md](docs/packages/fr3-viz.md). Tests: `pixi run -e humble test-viz`

External packages, changed in their own repos, not here:

- **experiment_logger** — run logging and loading; public repo `Applied-Dynamics-Lab/experiment-logger`, pinned by tag in the core dependencies (every env)
- From the private `Applied-Dynamics-Lab/adl-python` repo, pinned by commit (`rev`) in the `haptic` feature only, so the other envs install without access to it. The `external/adl-python` submodule is the same repo, for developing it and for the rim-delays analysis tools; pixi does not install from it.
  - **pyrim** — ROS-free RIM core: interface frame, `RIMCalculator`, thread-safe `RIMIntegrator`, `RIM` facade
  - **haptic_teleop** — ROS-free haptic loop process, rendering methods (ZOH, linear, TDPA, proxy), devices
  - **utilities** — shared helpers

Put new code in `src/` as a colcon package if it needs ROS resources (msgs, launch, `ament_index` lookups); otherwise in `python/` with a `pyproject.toml` added to `pixi.toml`.

## Controller Strategy

**Default precision strategy for Cartesian tracking:**
1. Generate Cartesian waypoints in Python
2. Solve sequential dense IK → joint trajectory (via PyRoki + JAX)
3. Execute through `joint_trajectory_controller`

Controller switching is explicit via controller_manager services. `Robot.home()` and trajectory execution automatically switch to `joint_trajectory_controller` when needed.

**Server-side controllers to be aware of:** `joint_trajectory_controller`, `osc_controller`, `joint_space_controller`, `fr3_pose_controller`, `cartesian_impedance_controller`, `joint_impedance_controller`.

## IK, Planning and Topics

IK/planning rules (PyRoki + JAX, sequential dense IK) and the `arm_client` topic/service list: [src/arm_client/CLAUDE.md](src/arm_client/CLAUDE.md).

## Robot API Patterns

- Call `Robot.wait_until_ready()` before commanding motion.
- `Robot.move_to_joints(q, duration=None)` moves in joint space through `joint_trajectory_controller` (switched to); it refuses targets outside the joint limits. `home()` goes through it.
- `Robot.fk(q=None)` / `Robot.ik(position | pose, q_seed=None)` use the model only (nothing moves), defaulting to the current state; `ik` raises when unreachable. `arm_client.planning.kinematics.FR3Kinematics` is the same without a robot.
- `Robot.record(name, notes=, metadata=)` is a context manager recording `joint_states`, `ee_pose`, `ee_wrench`, `target_pose` to `$FRANKA_DATA_DIR/runs/<name>/` (`arm_client.recording`; each user's data folder, `arm_client.paths.data_dir()`; unset: `data/runs/`); `run.log(stream, values)` adds samples on the same clock. Never overwrites a run. Recorded by a separate process by default (`ProcessRecording`, `arm_client.recorder_process`; `process=False` for the in-process `Recording`); `robot_state=True` then keeps every `FrankaRobotState` (1 kHz). Defaults from `RobotConfig.recording` (`RecordingConfig`: rate, robot state and its rate, process), set once per script; `record()` arguments override them.
- `Robot.franka_robot_state` keeps the 1 kHz message serialized and decodes the latest when read (one decode is ~0.4 ms of Python): never decode high-rate topics in the control process.
- `arm_client.teleop.ViserTeleop(robot)` drives `fr3_pose_controller` from a browser gizmo (pose targets at 30 Hz, deadband, clipped to the workspace box).
- `fr3` (`arm_client/cli.py`) wraps these for the terminal: `status`, `home`, `move`, `move-joints`, `teleop`, `record`, `controllers`, `switch`, and offline `fk` / `ik` / `camera` (preview, `--source usb|ros`, `--block` shows the tracked block). Motion commands confirm first unless `--yes`.
- `Robot.move_to()` dispatches based on active controller: joint-space active → IK + joint trajectory; otherwise → Cartesian interpolation + target pose publishing.
- `Robot.execute_sequence()` for ordered multi-step experiment pipelines (supports trajectories and callables).
- `Robot.online_planning()` for online IK in teleoperation loops.
- Avoid simultaneous command streams (continuous pose publishing vs. trajectory mode conflict).
- `Robot.set_target(pose, twist=None, accel=None)` sets the **reference**: the pose and its optional feedforward twist/accel are republished together (100 Hz, one timer). `target_twist`/`target_accel` are feedforward only (e.g. `osc_controller`), never a velocity command; they are not published unless given.
- `Robot.jog(linear, angular)` / `stop_jog()` send a **velocity command** on `target_jog` (only `fr3_pose_controller`, listed in `config.jog_controllers`). Exclusive with the reference: the pose is not republished from `jog()` until the next pose target.
- With `fr3_pose_controller`, send pose goals once (`set_target` / `move_to`): the controller replans a jerk-limited move (Ruckig) on every new target, limits in `configs/controllers/fr3_pose/`.

## Data Logging

Do not assume synchronized sample counts between pose and joint streams. Always use explicit per-stream timestamps when computing derivatives, delays, or tracking error.

## Haptic Teleoperation (`fr3_haptic`)

Architecture, key files, safety-relevant ordering and tuning: [python/fr3_haptic/CLAUDE.md](python/fr3_haptic/CLAUDE.md).

## Development Conventions

- Extend `Robot` and the planning/control helper modules rather than duplicating ROS plumbing in new packages.
- Reuse existing controller parameter clients and config YAMLs — do not hardcode gains in scripts.
- When adding new controller support, update both the arm_client API surface/config references and the server-side controller configuration/launch assumptions.
- Reference examples in `examples/` (especially `00_home.py`, `02_move_to.py`, `07_follow_trajectory.py`, `08_execute_sequence.py`) to stay aligned with current API behavior.
