# fr3_viz

Replays of FR3 runs in [Rerun](https://rerun.io) (the robot in 3D, targets, plots, metrics, at any speed), and
a web page listing the runs with their metrics. It reads any `experiment_logger` run directory (`samples.mcap` +
`metadata.json`), the same for robot runs (`fr3_gym`, `Robot.record`) and contact_lab's sim runs.

```bash
pixi run -e humble viz                                    # index of experiments/ and data/ -> http://localhost:8000
pixi run -e humble fr3-viz serve ~/data/nonprehensile     # other folders
pixi run -e humble fr3-viz view experiments/pivot_sim2real/data/reach_0_20261215_161756   # desktop viewer
pixi run -e humble fr3-viz convert RUN [-o FILE.rrd]      # write the replay only
pixi run -e humble fr3-viz list                           # the index in the terminal
```

Click a run's name on the index to open its replay in Rerun's web viewer (a second local server, port 9090,
same version as the SDK). The first open converts the run (a few seconds). The replay is then cached in
`<run>/.fr3_viz/replay.rrd`, next to `summary.json` with the index metrics. Both are redone when the recording or
fr3_viz changes (restart the server after changing fr3_viz). From another machine: `--host 0.0.0.0`, then open
`http://<this machine>:8000`. Nothing leaves the network.

In the viewer:
- The time bar at the bottom has play/pause, the playback speed (click `1.00x`; e.g. 0.25x) and loop.
- Drag on a plot to zoom, double-click to reset, and click in a plot to move the time cursor; the 3D view follows.
- Layout tweaks last until the page is closed.

## Layouts

**reach** (`fr3_gym` `ReachTask`, contact_lab `reach_test.py`):
- **3D**: the robot (link meshes posed by FK of the measured joints), the target (red), the fingertip (green) with
  its path, and the sim fingertip (blue) when a sim run is overlaid.
- **Position**: target / robot / sim per axis [mm], relative to the start.
- **Tracking error**: fingertip − target per axis and its norm.
- **Force & timing**: flange wrench, loop timing, libfranka's command success rate, segment.
- **Joints**: q, dq, commanded and measured torque (`robot_state`), over the episode.
- **Summary** table (this run vs sim) and the per-segment metrics; **Events** (segments, reset, abort...).

Robot reach runs are overlaid with contact_lab's sim run `$NONPREHENSILE_DATA/reach/sim` (default
`~/data/nonprehensile/reach/sim`) when it exists. Use `--sim PATH` for another run, `--no-sim` for none. The sim
programme is drawn from the robot's start, and both are aligned on the first action (time 0).

**Metrics** (`fr3_viz.reach`; error = fingertip − target at the same step), per segment:

| metric | meaning |
|---|---|
| rise [ms] | steps: 10 → 90 % of the distance actually moved along the step |
| overshoot [%] | beyond the segment's end target, % of the segment |
| settle [ms] | until within 2 mm of the end target (– never) |
| final [mm] | error over the segment's last 0.1 s: what friction leaves |
| RMS, max [mm] | error norm over the segment |
| cross [mm] | largest error perpendicular to the segment's axis |

The run's summary averages the segments. A segment ended by an abort is marked `(cut)` and left out. Loop
lateness, state age, force and the step period come from the `obs` stream.

**Other runs** (`generic`): the robot when joints were logged (`obs.joint_q`, `robot_state`, `joint_states`),
`ee_pose` / `target_pose` paths, a plot tab per stream (columns that change), events and metadata.

A **pivot** layout (camera images, block pose, tilt) is to come with the pivot runs (`run_fr3.py`). For a new task,
add a module like `reach.py` (log + metrics + blueprint), and dispatch on `Run.task` in `replay.py` / `index.py`.

## Tests

`pixi run -e humble test-viz`: synthetic runs (`tests/synthetic.py`: the reach programme followed by a first-order
lag, optionally with stiction or an abort) → metrics, `.rrd`, summaries and their cache, the server.
