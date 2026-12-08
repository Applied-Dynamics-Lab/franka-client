# Experiment template

Copy this folder to start an experiment:

```bash
cp -r experiments/_template experiments/my_exp      # inside franka-client
cp -r experiments/_template ~/my-project/my_exp      # or into your own repo
```

| File | What to change |
|---|---|
| `run.py` | The parameters at the top (`NAME`, `CONDITIONS`, ...) and `run_condition`: what the robot does in one run |
| `analyze.py` | `summarize`: the numbers you want from each run |

Run it (the server must be running, see the getting-started guide):

```bash
pixi run -e humble python experiments/my_exp/run.py
pixi run -e humble python experiments/my_exp/analyze.py experiments/my_exp/data/session_<...>.json
```

From your own repo, use franka-client's environment:
`pixi run --manifest-path ~/franka-client/pixi.toml -e humble python my_exp/run.py`.

Runs go to `data/` in this folder (ignored by git): one directory per run with `samples.mcap`
(open it in Foxglove) and `metadata.json` (the parameters). Commit the scripts, not the data.
See the docs page "Your own experiment".
