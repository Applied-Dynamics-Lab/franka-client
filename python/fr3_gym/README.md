# fr3_gym

The real Franka FR3 as a gymnasium environment, for running sim-trained policies. `FR3Env`
owns the robot side: the fixed-rate loop, the arm's state from one `FrankaRobotState` per
tick, the camera's block, safety checks, logging. A `Task` maps the action to a fingertip
target and the state to an observation. Plan and context: [SIM2REAL_PLAN.md](../../SIM2REAL_PLAN.md);
user guide: [docs/packages/fr3-gym.md](../../docs/packages/fr3-gym.md).

Policies whose code lives elsewhere (the pivot policy: adl-python
`projects/nonprehensile/deploy/`, with `pivot_core`) use **`TargetTask`**, a passthrough. This
file is the interface they rely on: changes to it are breaking changes.

## Running

In franka-client's `humble` env (ROS 2, `arm_client`, `fr3_gym`; numpy, scipy, OpenCV):

```bash
pixi run -e humble python external/adl-python/projects/nonprehensile/deploy/run_fr3.py ...
```

Needs, on the server: `osc_controller` with `configs/controllers/osc/pivot.yaml`
(`feedforward.wrench: true` for the force; joint friction compensation on, so the server needs
franka-server `feat/pivot-sim2real`'s `friction.*`) and the `franka_robot_state_broadcaster`
(`hw_type:=real`).

## Interface

```python
from arm_client.robot import Robot
from arm_client.perception import make_block_camera
from fr3_gym import FR3Env, SafetyLimits, TargetTask

robot = Robot(namespace="fr3")
camera = make_block_camera(); camera.start()
env = FR3Env(robot, TargetTask(observes_block=True), camera=camera,
             limits=SafetyLimits(workspace_low=..., workspace_high=...),   # base frame
             recording=run)                                               # robot.record(...) or None
env.move_to_start()                        # joint move to start_q, osc_controller, orientation held
env.move_fingertip(above_start)            # straight line, 5 cm/s, no force; then 0.5 s settle
env.move_fingertip(start)
env.tare(1.0)                              # flange wrench bias at rest, subtracted from then on
obs, info = env.reset(options={"in_place": True})   # the episode starts here (clock, logging)
while True:
    target, force = my_policy(obs)         # base frame [m], [N]
    obs, _, terminated, truncated, info = env.step({"target": target, "force": force},
                                                   log={"policy_obs": o, "policy_action": a})
    if terminated or truncated or my_success(obs):
        break
env.end_episode("success")                 # if the loop ended it (zero force, target kept)
env.move_fingertip(retreat)
env.close()
```

### Constructor

`FR3Env(robot, task, controller="osc_controller", tip_in_flange=(0, 0, 0.1534),
controller_point_in_flange=None, wrench_sign=-1.0, limits=None, recording=None,
dry_run=False, camera=None, ...)`

- `tip_in_flange`: fingertip centre in the flange frame (measured).
- `controller_point_in_flange`: the point the controller tracks; None = the Desk EE (`F_T_EE`).
  Once the server's `ee_offset` is the fingertip, pass `tip_in_flange`.
- `dry_run=True`: shadow mode, the same loop on the live state, nothing moved or published.
- `gc_during_episode`: `"on"` (default), `"freeze"` or `"off"`. A full Python garbage collection
  stops every thread of the process (~50 ms on the client with arm_client loaded, up to 135 ms
  seen in runs): `"freeze"` takes the setup's objects out of the collections during the episode
  (`fr3_gym.gcstats`).

### `TargetTask(rate=50, episode_time=8, start_q=Q_READY, observes_block=False, sends_force=True)`

**Action**: `{"target": (3,), "force": (3,)}` (force optional), or a `(3,)` / `(6,)` array.

- `target`: fingertip target, base frame [m]. Refused (episode aborted, arm held) if outside
  `limits.workspace_*` or more than `limits.max_target_lead` from the fingertip.
- `force`: feedforward force the robot applies at the fingertip, base frame [N]. Capped
  (scaled) to `limits.max_feedforward_force` (17.4 N). Sent with the moment that makes the net
  moment about the fingertip zero.

**Observation** (dict; the arm right after the step's tick; base frame, SI):

| key | shape | |
|---|---|---|
| `robot_q`, `robot_qd` | 7 | measured joints [rad], [rad/s] (1 kHz state, one message) |
| `fingertip` | 3 | fingertip centre [m] (forward kinematics of `O_T_EE`) |
| `flange_wrench` | 6 | force [N] and moment [N m] the contact applies to the hand, about the flange, in the flange frame, minus the tare (from `O_F_ext_hat_K`) |
| `state_stamp` | | robot state time [s] |
| `target`, `force` | 3, 3 | what was sent last |
| `t` | | episode time [s] (steps × period) |
| `block_visible` | | 1.0 if the latest processed frame showed the block (`observes_block`) |
| `block_pos` | 3 | block centre [m], last visible estimate (held through dropouts) |
| `block_R` | 3×3 | block orientation, columns = block axes (contact_lab's block frame) |
| `block_quat` | 4 | same, `(qx, qy, qz, qw)` |
| `block_stamp` | | capture time of the held estimate [s], host clock: frame intervals for velocities |
| `block_age` | | capture → this tick [s] |
| `tilt`, `slip` | | [rad], pivot-edge y minus its value at reset [m] |

**Episode end**: `terminated` on a safety abort (`info["abort"]` says why: force over
`limits.max_force`, stale state or block, robot fault, late loop, refused target);
`truncated` at `episode_time`; or the caller's `end_episode(label)`. In every case the force
is zeroed first. `step()` after an abort raises `EpisodeAborted`.

### Logging (`recording=`)

Per step, on the same clock: stream `action` (`target`, `force`, the `log=` values: same keys
and shapes at every step) and stream `obs` (`fingertip`, `joint_q`, `joint_qd`,
`flange_wrench`, `force_norm`, `lateness`, `state_age`, `state_stamp`,
`command_success_rate`, `gc_ms` / `gc_gen` (Python garbage collection time since the previous
step, highest generation, -1 none), block values). Stream `event`: `reset`, `tare`, `abort`, and the
`end_episode` labels.

### Task metrics (`fr3_gym.tasks.TASK_METRICS`)

`TASK_METRICS[task](streams, metadata) -> dict`: a task's metrics from its logged streams (the frames of
`experiment_logger.load_streams`), for the run's `metadata["task"]`. Flat scalars, plus tables (lists of dicts);
rows with `t_start` [s from the first action] and `label` mark the replay's timeline; optional `start` (the
fingertip where the episode started). Plain numpy: the viewer (`python/fr3_viz`) calls it, the env never does.
`reach`: per-segment rise time, overshoot, settle, final error (`tasks/reach_metrics.py`).

### Checks before the first episode (`fr3_gym.checks`)

- `check_ft(env)`: press the fingertip down by hand; base z force must be negative.
- `check_ff(env)` (arm held, free air): +5 N along y must move the fingertip ~+1.8 mm.

## Without a robot

`fr3_gym.testing` has `FakeTime`, `FakeRobot` (perfect tracking, `contact_force`,
`wrench_bias`, records `published` / `wrenches`) and `FakeCamera` (`capture(position=, tilt=)`):

```python
from fr3_gym.testing import FakeCamera, FakeRobot, FakeTime
ft = FakeTime(); robot = FakeRobot(ft); camera = FakeCamera(ft); camera.capture()
env = FR3Env(robot, TargetTask(observes_block=True), camera=camera, **ft.env_kwargs())
```

Tests: `pixi run -e humble test-gym`.
