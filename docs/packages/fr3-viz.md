# Run viewer (fr3_viz)

Replays of recorded runs in [Rerun](https://rerun.io): the robot in 3D, the target and fingertip, the block, forces,
timing and joints, with the run's metrics, at any playback speed. A web page lists the runs with their metrics and
opens each one in the browser. Use it to check a run right after recording it, or to debug a policy step by step.

It reads any run recorded with `experiment_logger` (`samples.mcap` + `metadata.json`): `Robot.record`,
`fr3_gym.FR3Env`, adl-python's `run_fr3.py`, and contact_lab's sim runs.

## Setup: your data folder

Each user keeps their runs in their own folder, given by the `FRANKA_DATA_DIR` environment variable. Set it once,
in `~/.bashrc` (or `~/.zshrc`):

```bash
export FRANKA_DATA_DIR="/your/data/dir/path"
```

Open a new terminal (or `source ~/.bashrc`) for it to apply. The recorders write there (`robot.record`,
`fr3 record`, the experiments, `run_fr3.py`), the viewer searches this folder for runs, and
relative paths given to it are taken from there. Without it, the viewer searches franka-client's `experiments/`
and `data/`.

## Start the viewer

From the franka-client repository:

```bash
pixi run -e humble viz
```

Then open [http://localhost:8000](http://localhost:8000) and click a run's name to replay it. The first opening of
a run converts it (a few seconds); it is cached after that.

**Other folders.** Give them as arguments, absolute or relative to `$FRANKA_DATA_DIR`:

```bash
pixi run -e humble fr3-viz serve pivot_sim2real ~/git/adl-python/projects/nonprehensile/deploy/runs
```

**Port already in use.** The viewer uses two ports: 8000 (the index page) and 9090 (Rerun's web viewer). If one is
taken, for example by another user's viewer, it stops and prints the command to run on the next free ports:

```text
[fr3_viz] port 8000 (index) already in use (another fr3-viz running? it is then at http://localhost:8000/). On free ports:

    pixi run -e humble fr3-viz serve --port 8001 --viewer-port 9090
```

Run that command, then open the index at the new port (here [http://localhost:8001](http://localhost:8001)).

**From another computer.** Add `--host 0.0.0.0`, then open `http://<this computer>:8000`. Nothing is sent outside
the network.

**Other commands:**

| command | does |
|---|---|
| `pixi run -e humble fr3-viz view RUN` | opens one run in the desktop viewer |
| `pixi run -e humble fr3-viz convert RUN -o FILE.rrd` | writes the replay file only (to share it, or open it later with `rerun FILE.rrd`) |
| `pixi run -e humble fr3-viz list` | the runs and their metrics in the terminal |
| `--sim PATH` / `--no-sim` | compare with another sim run / with none |

Stop the viewer with Ctrl-C. Restart it after updating franka-client, so the runs are converted again.

## In the viewer

- **Play and slow down**: the bar at the bottom has play/pause and the playback speed (click `1.00x`, e.g. `0.25x`).
- **Move in time**: click or drag in any plot; the 3D view follows. Drag to zoom a plot, double-click to reset it.
- **Left**: the 3D view, the **Summary** (metrics, this run vs the sim) and the **Events** (reset, segments,
  abort...). **Right**: the plot tabs.

The tabs depend on what the run logged:

| tab | shows |
|---|---|
| Position, Tracking error | target vs fingertip per axis (and the sim run's), the error |
| Force | measured force and moment on the hand, the commanded feedforward force (also an arrow in 3D) |
| Block | block position (held and per camera frame), tilt, slip, detection status, camera latency |
| Timing | loop period, lateness, robot state age, libfranka's command success rate |
| Joints | joint positions, velocities, commanded and measured torques |
| `action (other)`, `obs (other)`, ... | every other logged value that changes, e.g. the policy's observation and action |

## Debugging a policy

1. Record the episode. Every recorder writes to your data folder: `run_fr3.py` to
   `$FRANKA_DATA_DIR/nonprehensile/fr3/`, the experiments to `$FRANKA_DATA_DIR/<experiment>/`,
   `robot.record` and `fr3 record` to `$FRANKA_DATA_DIR/runs/`. The viewer lists them all.
2. Open the run: the outcome and the abort reason, if any, are on the index and in Events.
3. Play it at `0.25x` with the 3D view: the fingertip (green) against its target (red), the commanded force
   (orange arrow), the block.
4. In the tabs, find the step where it goes wrong: Tracking error for the controller, Block for the camera
   (dropouts, latency, jumps), `action (other)` / `obs (other)` for what the policy saw and sent, Timing for late
   loops.
5. Compare with the sim: robot reach runs are shown with contact_lab's sim run when found
   (`$FRANKA_DATA_DIR/nonprehensile/reach/sim` or `~/data/nonprehensile/reach/sim`); `--sim PATH` picks another.

Layouts, metrics and how to give a new task its own metrics: [python/fr3_viz/README.md](https://github.com/Applied-Dynamics-Lab/franka-client/blob/main/python/fr3_viz/README.md).
