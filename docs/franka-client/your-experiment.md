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
| `.gitignore` | Keeps `data/` (the recorded runs) out of git. |

There are two places to keep it.

## Option 1: in franka-client

Simplest: your experiment lives next to the others, in `experiments/`.

```bash
cd franka-client
git switch -c exp/my-exp                      # your own branch
cp -r experiments/_template experiments/my_exp
pixi run -e humble python experiments/my_exp/run.py
```

Good for lab experiments that others may rerun, and when you change the client itself along the
way. Commit the scripts (not the data) on your branch, and open a pull request for what is useful
to others (a fix, a new `Robot` method).

## Option 2: in your own repo

Your project has its own repo; franka-client stays a separate clone that you only update.
Your scripts run in franka-client's environment, with `--manifest-path`:

```bash
git clone https://github.com/Applied-Dynamics-Lab/franka-client.git ~/franka-client
cd ~/franka-client && pixi install && pixi run setup-colcon && pixi run -e humble build

cd ~/my-project
cp -r ~/franka-client/experiments/_template my_exp
pixi run --manifest-path ~/franka-client/pixi.toml -e humble python my_exp/run.py
```

The script runs in your folder: the runs are written to `my_exp/data/`. An alias saves typing:

```bash
alias fr3py='pixi run --manifest-path ~/franka-client/pixi.toml -e humble python'
fr3py my_exp/run.py
```

`pixi shell --manifest-path ~/franka-client/pixi.toml -e humble` opens a shell with the same
environment (`python`, `fr3`, `ros2`). In VS Code, select the interpreter
`~/franka-client/.pixi/envs/humble/bin/python` and see
[Debugging in VS Code](arm-client.md#debugging-in-vs-code) for the ROS variables.

!!! note "Extra Python packages"

    The environment is franka-client's: a package it does not have cannot be added from your repo.
    If it is generally useful, add it to franka-client's `pixi.toml` (pull request); otherwise
    use option 1 on a branch, where you can add it.

Update the client with `git -C ~/franka-client pull && pixi run --manifest-path ~/franka-client/pixi.toml -e humble build`.
Write down the franka-client commit your runs used (`git -C ~/franka-client rev-parse HEAD`) in
your notes or `metadata`.

## Writing the experiment

The [Franka Client](arm-client.md) page has the full API. What an experiment usually needs:

```python
from arm_client.robot import Robot

robot = Robot(namespace="fr3")
robot.wait_until_ready()
robot.home()

with robot.record("approach_slow", output_dir="data", metadata={"speed_m_s": 0.02}) as run:
    robot.move_to(position=[0.4, 0.0, 0.3], speed=0.02)
    run.log("event", {"label": "contact"})       # your own values, same clock

robot.shutdown()
```

- **Parameters at the top of the script**, not on the command line: the script is the record
  of what was run. Put them in `metadata` too, so each run carries them in `metadata.json`.
- **One run per condition**, each with its own name. A run is never overwritten: a second
  `approach_slow` becomes `approach_slow_2`. The template adds the date and time to every name.
- **Recorded by default:** `joint_states`, `ee_pose`, `ee_wrench` (external force), `target_pose`;
  `robot_state=True` adds the full robot state. `run.log(stream, values)` adds your own streams.
- **Streams have their own sample times.** Use each stream's `ts` column; do not assume the pose
  and joint samples line up.
- Use `robot.shutdown()` at the end (the template does it in a `finally`).

## Analysing the runs

Each run directory has `samples.mcap` (open it in [Foxglove](https://app.foxglove.dev) to look
at the signals) and `metadata.json` (parameters, notes, git commit). Load a run in Python with
`experiment_logger`:

```python
from experiment_logger import load_streams

data = load_streams("my_exp/data/approach_slow")   # {stream: pandas DataFrame}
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
| `run.py`, `analyze.py`, notebooks, configs | `data/` (runs can be large: keep them on a drive and note where) |
| A README: what the experiment measures, how to run it | Notebook outputs with large figures (clear them) |
