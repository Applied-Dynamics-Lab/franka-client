# Your own experiment

How to write, run and keep your own experiment with the FR3. It assumes franka-client is
installed and built ([Getting Started](../getting-started.md), step 4).

An experiment is a Python script that moves the robot and records what happens, plus the analysis
of the recorded runs. [`experiments/_template/`](https://github.com/Applied-Dynamics-Lab/franka-client/tree/main/experiments/_template)
is a working starting point:

| File | What it does |
|---|---|
| `run.py` | Parameters at the top (`NAME`, `CONDITIONS`, speeds, ...), then one recorded run per condition. Each run is summarized when it ends, and a session file lists the runs of the invocation. |
| `analyze.py` | `summarize(run_dir)`: numbers per run. Run it on a session file to compare the runs. No ROS needed. |
| `.gitignore` | Keeps `data/` out of git (where runs go if `FRANKA_DATA_DIR` is not set). |

## Start an experiment

Experiments live in franka-client, in `experiments/`, on your own branch:

```bash
cd franka-client
git switch -c exp/my-exp                      # your own branch
cp -r experiments/_template experiments/my_exp
pixi run -e humble python experiments/my_exp/run.py
```

`pixi shell -e humble` opens a shell with the environment (`python`, `fr3`, `ros2`). In VS Code,
select the interpreter `.pixi/envs/humble/bin/python` and see
[Debugging in VS Code](arm-client.md#debugging-in-vs-code) for the ROS variables.

Commit the scripts (not the data) on your branch, and open a pull request for what is useful to
others (a fix, a new `Robot` method). A Python package the environment does not have goes in
`pixi.toml` (`pixi add --pypi <name> --feature humble`).

## Writing the experiment

The [Franka Client](arm-client.md) page has the full API. What an experiment usually needs:

```python
from arm_client.paths import data_dir
from arm_client.robot import Robot

DATA_DIR = data_dir("my_exp")    # $FRANKA_DATA_DIR/my_exp: your data folder (see Getting Started)

robot = Robot(namespace="fr3")
robot.wait_until_ready()
robot.home()

with robot.record("approach_slow", output_dir=DATA_DIR, metadata={"speed_m_s": 0.02}) as run:
    robot.move_to(position=[0.4, 0.0, 0.3], speed=0.02)
    run.log("event", {"label": "contact"})       # your own values, same clock

robot.shutdown()
```

- **Parameters at the top of the script**, not on the command line: the script is the record
  of what was run. Put them in `metadata` too, so each run carries them in `metadata.json`.
- **One run per condition**, each with its own name. A run is never overwritten: a second
  `approach_slow` becomes `approach_slow_2`. The template adds the date and time to every name.
- **Recorded by default:** `joint_states`, `ee_pose`, `ee_wrench` (external force), `target_pose`;
  `robot_state=True` adds the full robot state, at 1 kHz (about 50 MB a minute).
  `run.log(stream, values)` adds your own streams.
- **Streams have their own sample times.** Use each stream's `ts` column; do not assume the pose
  and joint samples line up.
- Use `robot.shutdown()` at the end (the template does it in a `finally`).

## Analysing the runs

Each run directory has `samples.mcap` and `metadata.json` (parameters, notes, git commit). To look
at the signals, replay the runs with the [run viewer](../packages/fr3-viz.md) (`pixi run -e humble viz`)
or open `samples.mcap` in [Foxglove](https://app.foxglove.dev). Load a run in Python with
`experiment_logger`:

```python
from experiment_logger import load_streams

data = load_streams(DATA_DIR / "approach_slow")   # {stream: pandas DataFrame}
ee = data["ee_pose"]
ee[["ts", "pose.position.x", "pose.position.z"]].plot(x="ts")
```

Analysis needs no ROS and no robot. On a laptop without franka-client:

```bash
pip install "experiment_logger[plot] @ git+https://github.com/Applied-Dynamics-Lab/experiment-logger"
```

## What to commit

| Commit | Do not commit |
|---|---|
| `run.py`, `analyze.py`, notebooks, configs | the runs (they are in your data folder, not in the repository) |
| A README: what the experiment measures, how to run it | Notebook outputs with large figures (clear them) |
