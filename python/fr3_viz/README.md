# fr3_viz

Replays of FR3 runs in [Rerun](https://rerun.io) (the robot in 3D, targets, plots, metrics, at any speed), and
a web page listing the runs with their metrics. It reads any `experiment_logger` run directory (`samples.mcap` +
`metadata.json`), the same for robot runs (`fr3_gym`, `Robot.record`) and contact_lab's sim runs.

Set your data folder once (e.g. in `~/.bashrc`); runs are searched there, and relative paths resolved there:

```bash
export FRANKA_DATA_DIR=/usr/local/data/$USER/data
```

```bash
pixi run -e humble viz                                    # index of $FRANKA_DATA_DIR -> http://localhost:8000
pixi run -e humble fr3-viz serve pivot_sim2real ~/other   # other folders (relative: in $FRANKA_DATA_DIR)
pixi run -e humble fr3-viz view RUN                       # desktop viewer
pixi run -e humble fr3-viz convert RUN [-o FILE.rrd]      # write the replay only
pixi run -e humble fr3-viz list                           # the index in the terminal
```

Without `FRANKA_DATA_DIR`, franka-client's `experiments/` and `data/` are searched. User guide (setup, busy ports,
debugging a policy): [docs/packages/fr3-viz.md](../../docs/packages/fr3-viz.md).

Click a run's name on the index to open its replay in Rerun's web viewer (a second local server, port 9090,
same version as the SDK). The first open converts the run (a few seconds). The replay is then cached in
`<run>/.fr3_viz/replay.rrd`, next to `summary.json` with the index metrics. Both are redone when the recording or
fr3_viz changes (restart the server after changing fr3_viz). If port 8000 or 9090 is taken, the server stops and
prints the command with the next free ports (`--port`, `--viewer-port`). From another machine: `--host 0.0.0.0`,
then open `http://<this machine>:8000`. Nothing leaves the network.

In the viewer:
- The time bar at the bottom has play/pause, the playback speed (click `1.00x`; e.g. 0.25x) and loop.
- Drag on a plot to zoom, double-click to reset, and click in a plot to move the time cursor; the 3D view follows.
- Layout tweaks last until the page is closed.

## One layout, from what the run logged

There is no per-task viewer code. The layout is built from the stream and column names (fr3_gym's `FR3Env` and
contact_lab's names), so any task's runs get the parts they logged:

| logged | shown |
|---|---|
| joints: `robot_state` (`measured_joint_state.*`), else `obs.joint_q` / `joint_states` | the robot in 3D (URDF meshes, FK), **Joints** tab (q, dq, commanded and measured torque, over the episode) |
| `action.target`, `obs.fingertip` | target (red) and fingertip (green) in 3D, **Position** (from the start) and **Tracking error** tabs |
| `action.force`; `obs.force_norm`, `obs.flange_wrench` | commanded force arrow at the fingertip, **Force** tab |
| `obs.block_pos` / `block_quat`, `tilt`, `slip`, `block_*`; `camera` stream | the block in 3D (size from `block_size_dwh` in the metadata or `meta.json`), **Block** tab |
| `obs.lateness`, `state_age`, `command_success_rate` | **Timing** tab |
| `ee_pose` / `target_pose` | paths in 3D |
| any other column that changes | a tab per stream (`action (other)`, `obs (other)`, `haptic`, ...) |

Left: the 3D view, **Summary** (metrics, this run vs sim) and **Events** (the run's events and the task's segments).

**Sim overlay.** Robot reach runs are overlaid with contact_lab's sim run `reach/sim` under `$NONPREHENSILE_DATA`,
else the first found of `$FRANKA_DATA_DIR/nonprehensile` and `~/data/nonprehensile`. Use `--sim PATH` for another run, `--no-sim` for none. The sim is
drawn from the robot's start (the task's `start` metric, else the fingertip at `reset`), and both are aligned on
the first action (time 0). Its fingertip, tracking error, tilt and metrics are shown next to the run's.

## Metrics

`fr3_viz.metrics`, three kinds, all shown in the Summary panel and (scalars) on the index page:

- **generic**, from the stream conventions: steps, duration, period, fingertip − target error (RMS, max), force
  max, loop lateness, state age, command success, tilt max, block visible fraction.
- **task**, defined next to the task in fr3_gym: `fr3_gym.tasks.TASK_METRICS[task](streams, metadata)`, the task
  being `metadata["task"]` (or recognized: contact_lab's reach, `run_fr3.py`'s pivot). Scalars, plus tables
  (lists of dicts); table rows with `t_start` and `label` also go to Events. Reach: per-segment rise time,
  overshoot, settle, final error, RMS, cross-axis error (`fr3_gym/tasks/reach_metrics.py`).
- **summary**: a `summary.json` the runner wrote in the run directory (adl-python's `run_fr3.py`), as it is; its
  `result` is the run's outcome.

**A new task** needs nothing here. Log with the conventions above; for task metrics, add a function to
`TASK_METRICS` next to the task (plain numpy, no viewer dependency), or write a `summary.json`.

## Tests

`pixi run -e humble test-viz`: synthetic runs (`tests/synthetic.py`: reach runs with a first-order lag, stiction or
an abort; a pivot-style run with block, force, camera and `summary.json`; a run of unknown streams) → metrics,
layout tabs, `.rrd`, summaries and their cache, the server. The reach metrics are tested in fr3_gym
(`tests/test_reach_metrics.py`).
