# Policies on the robot (fr3_gym)

`fr3_gym` runs a policy trained in simulation on the real FR3, through a
[gymnasium](https://gymnasium.farama.org) environment: `obs, info = env.reset()`, then
`obs, reward, terminated, truncated, info = env.step(action)` at a fixed rate, as in the sim.

The environment, `FR3Env`, handles everything on the robot side: the loop at the policy's rate, the
arm's state, the block seen by the camera, the safety checks and the recording. What is specific to
a task (what the policy observes, what its action means, when the episode ends) is in a small
`Task` class. The task code stays the same in a dry run, on the robot and in the tests without a
robot.

It is for policies that send a **fingertip target** (and optionally a **force** at the fingertip)
at 10 to 100 Hz, on `osc_controller`. The fingertip orientation is held.

## Before you start

- **Server**: `osc_controller` and the `franka_robot_state_broadcaster` (server started with
  `hw_type:=real`). For a force action, `osc_controller` with `feedforward.wrench: true` (preset
  `configs/controllers/osc/pivot.yaml`, which also turns on the joint friction compensation: the
  server needs franka-server `feat/pivot-sim2real`, otherwise it refuses the whole file).
- **Client**: the `humble` environment ([Getting Started](../getting-started.md), step 4) and your
  data folder, `FRANKA_DATA_DIR` (step 5): episodes are recorded there.
- **Camera** (tasks that observe the block): the RealSense on the client, calibrated
  (`experiments/pivot_sim2real/calibrate_camera.py`). Check it with `pixi run -e humble fr3 camera --block`.

## Try it: the reach task

`ReachTask` replays contact_lab's reach programme: 1 cm steps then 10 cm moves along x, y and z,
from the ready pose. It needs no policy, no camera and no contact, and checks the whole chain
(loop, state, tracking, safety, recording) against the sim.

```bash
pixi run -e humble python experiments/pivot_sim2real/reach.py --dry-run   # reads and logs, moves nothing
pixi run -e humble python experiments/pivot_sim2real/reach.py             # asks before moving
pixi run -e humble viz                                                    # replay the runs
```

The runs are written to `$FRANKA_DATA_DIR/pivot_sim2real/`. In the [run viewer](fr3-viz.md), a
reach run shows the fingertip against the target and the sim's, with the rise time, overshoot and
final error of each segment.

## The pivot policy

The pivot policy and its observation code live in adl-python, with the training code
(`projects/nonprehensile/deploy/run_fr3.py`). The script runs in franka-client's environment and
uses `FR3Env` with `TargetTask`, which passes the policy's target and force through:

```bash
pixi run -e humble python <adl-python>/projects/nonprehensile/deploy/run_fr3.py --check-ft   # the force sensor's sign
pixi run -e humble python <adl-python>/projects/nonprehensile/deploy/run_fr3.py \
    --model policy.npz --run-name t01 --dry-run                                         # shadow mode
```

Episodes are written to `$FRANKA_DATA_DIR/nonprehensile/fr3/<run-name>/`. Steps and checks:
[SIM2REAL_PLAN.md](https://github.com/Applied-Dynamics-Lab/franka-client/blob/main/SIM2REAL_PLAN.md).

## An episode in Python

```python
from arm_client.paths import data_dir
from arm_client.robot import Robot
from fr3_gym import FR3Env, SafetyLimits
from fr3_gym.tasks import ReachTask

robot = Robot(namespace="fr3")
robot.wait_until_ready()
with robot.record("reach_try", output_dir=data_dir("my_exp"), metadata={"task": "reach"}, robot_state=True) as run:
    env = FR3Env(robot, ReachTask(), limits=SafetyLimits(max_force=15.0), recording=run)
    try:
        env.wait_for_state()
        obs, info = env.reset()                  # joint move to the task's start pose, then the episode starts
        while True:
            action = env.action_space.sample()   # your policy
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
    finally:
        env.close()
print(info["abort"])                             # None, or why the episode was stopped
```

`dry_run=True` (shadow mode) runs the same loop on the live state: nothing is switched, published
or moved. Use it first with every new policy.

## Safety

The environment stops the episode (`terminated`, with the reason in `info["abort"]`) when:

| check | limit (`SafetyLimits`) |
|---|---|
| contact force too high | `max_force` (25 N; keep it at or below the server's contact limit) |
| target outside the workspace box, or too far from the fingertip | `workspace_low` / `workspace_high`, `max_target_lead` (5 cm) |
| robot state too old, robot fault | `max_state_age` (20 ms) |
| loop late | `max_lateness` (2 periods) |
| block estimate too old (tasks that observe the block) | `max_block_age` (0.15 s) |

On any stop, the force is zeroed first and the arm holds its position. The feedforward force is
also capped (`max_feedforward_force`, 17.4 N). The episode is truncated after the task's
`episode_time`.

## What is recorded

With `recording=` (a `robot.record(...)` run), every step is logged on the same clock:

- `action`: the target and force sent, and any values you pass with `env.step(action, log={...})`
  (e.g. the policy's own observation and action vector);
- `obs`: fingertip, joints, wrench, loop timing, block;
- `event`: `reset`, `tare`, `abort` and the labels of `end_episode`;
- with `robot_state=True`, the full robot state at 1 kHz (recorded by a separate process, which
  never pauses the loop); with a camera, every frame.

Robot and sim runs use the same streams, so the [run viewer](fr3-viz.md) and the analysis scripts
load both the same way.

## Adding a task

A task is a class in `python/fr3_gym/src/fr3_gym/tasks/`, subclass of `fr3_gym.Task`:

| | |
|---|---|
| `rate`, `episode_time`, `start_q` | policy rate [Hz], episode length [s], joint pose the episode starts from |
| `observation_space`, `action_space` | as in gymnasium, the same as in the sim |
| `reset(snapshot)` | the first fingertip target (usually where the fingertip is) |
| `target(action, snapshot, target, t)` | the next fingertip target from the action, or a `Command(target, force)` |
| `observe(snapshot, target, t)` | the policy's observation, from the state (`snapshot.q`, `snapshot.fingertip`, `snapshot.block`, ...) |
| `terminated(snapshot, t)` | optional: success or failure of the task |
| `observes_block`, `sends_force` | the policy uses the block (the env then needs a camera) / sends a force |

Record the task's name in the run (`metadata={"task": "my_task"}`) and, optionally, add its metrics
to `fr3_gym.tasks.TASK_METRICS`: `TASK_METRICS["my_task"] = my_metrics`, a function of the
recorded streams that returns numbers. The run viewer and the index then show them. The plots need
nothing: the viewer builds them from the stream names.

Test it without a robot with the fakes in `fr3_gym.testing` (`FakeRobot`, `FakeCamera`, `FakeTime`),
as in `python/fr3_gym/tests/`:

```bash
pixi run -e humble test-gym
```

The full interface (observation keys, units, frames, logging) is in
[python/fr3_gym/README.md](https://github.com/Applied-Dynamics-Lab/franka-client/blob/main/python/fr3_gym/README.md).
