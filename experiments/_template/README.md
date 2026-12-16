# Experiment template

Copy this folder to start an experiment:

```bash
cp -r experiments/_template experiments/my_exp
```

| File | What to change |
|---|---|
| `run.py` | The parameters at the top (`NAME`, `CONDITIONS`, ...) and `run_condition`: what the robot does in one run |
| `analyze.py` | `summarize`: the numbers you want from each run |

Run it (the server must be running, see the getting-started guide):

```bash
pixi run -e humble python experiments/my_exp/run.py
pixi run -e humble python experiments/my_exp/analyze.py $FRANKA_DATA_DIR/my_exp/session_<...>.json
```

Runs go to `$FRANKA_DATA_DIR/<this folder>/` (your data folder, see the docs page "Run viewer"; if
the variable is unset: `data/` in this folder, ignored by git): one directory per run with
`samples.mcap` and `metadata.json` (the parameters). See them with `pixi run -e humble viz`. Commit the
scripts, not the data.
See the docs page "Your own experiment".
