# Cleanup plan

Goal: make the FR3 easy for others to use — a clean client repo, ROS-agnostic commands to run
experiments and record data, and docs that match the code.

Order agreed: **1. clean and merge the branches → 2. rename the repo → 3. client API and docs →
4. server (later)**.

Status as of 2026-12-03. Branch `feat/client-api` holds everything below that is marked done
(it is `feat/rim-delay-experiments` + the client API). Nothing past `080edc0` is pushed.

## 1. Clean and merge the branches

### Cleanup — done (on `feat/rim-delay-experiments`, then `feat/client-api`)

- [x] Missing imports, stale files (`experiments/rim-delays/old/`, `HANDOFF_osc_controller.md`),
      CLAUDE.md paths (`080edc0`, pushed)
- [x] Stale Inverse3 tests rewritten; ament flake8/pep257/copyright template tests dropped (`bb21885`)
- [x] `src/teleop` (teleop, inverse3_ros2, network_sim) removed, kept on the local branch
      `archive/legacy-ros-packages`; 5G trace moved to `python/fr3_haptic/data/` (`3d92bd9`)
- [x] Legacy fr3_haptic RIM orchestrator removed; only `fr3_teleop` and `fr3_plot` remain (`5a89db0`)
- [x] `fr3_teleop`: a failed setup is undone, `--guide` is checked before the robot moves;
      README and CLAUDE.md rewritten (`6888508`)

### Cleanup — left

`fr3_teleop` / `fr3_haptic` items are in [python/fr3_haptic/PLAN.md](python/fr3_haptic/PLAN.md).

- [x] `franka_rim` launch files needed the removed Inverse3 / teleop / network_sim nodes: removed
- [x] `docs/user-guide/delay-rim.md` removed, `docs/developer-guide/dev.md` points to `fr3 teleop` / `fr3_teleop`
- [x] Push the archive branch? `git push origin archive/legacy-ros-packages`

### Robot test — before merging (user)

On `feat/client-api` (contains the rim-delay branch; the `fr3_teleop` test is in the fr3_haptic plan):

- [ ] `fr3 status`, `fr3 home`
- [ ] `fr3 move-joints 0 -45 0 -135 0 90 45 --deg`, `fr3 move 0.4 0.1 0.3`
- [ ] `fr3 teleop` — is the motion smooth now?
- [ ] `python examples/10_record.py`, open the run in Foxglove

### Merges

- [ ] `feat/rim-delay-experiments` (+ `feat/client-api`) → `main` (PR)
- [ ] `main` → `feat/waveguide-demos`. Expected conflicts: `.vscode/settings.json`, and
      `pixi.toml` / `pixi.lock`. Keep waveguide's pixi feature split (haptic feature, `wg` env)
      and add the analysis env.
- [ ] Decide what to do with waveguide's ~10 MB of calibration `.db` / `.npz` files (LFS, or
      out of git)
- [ ] Clean up stale branches (`wg-gripper-*`, `worktree-full-random-probing-ik`) once merged

## 2. Rename and move the repo

Do both in one go, so links and remotes change once.

- [x] Name: **franka-client**. Still to fix: `external/adl-python/CLAUDE.md` calls it `franka_cim`
      (with the adl-python change in 2b).
- [x] New organization: **Applied-Dynamics-Lab** (https://github.com/Applied-Dynamics-Lab),
      where adl-python already is: the submodule URL in `.gitmodules` does not change.
- [x] Moved and renamed (2026-12-08): https://github.com/Applied-Dynamics-Lab/franka-client;
      the server too: https://github.com/Applied-Dynamics-Lab/franka-server
- [ ] Tell the current users (new URL, `git remote set-url`, new docs link)
- [ ] Give the lab members access in the new org (team access does not move with a transfer).
- [x] Hard-coded org / repo names updated: README, docs, `zensical.toml`, pixi / pyproject
      project name, CLAUDE.md, `.devcontainer`, `.vscode/tasks.json`, `.github/instructions`, the
      absolute path in `examples/03_figure_eight.py`. Left as is: dated notes (FINDINGS.md,
      fr3_haptic PLAN.md), saved notebook outputs, `.vscode/launch.json` (absolute local paths).
- [ ] Docs site (GitHub Pages) re-published from the new location: check Pages is enabled on
      the new repo once the docs workflow runs on `main`
- [ ] Every clone (lab PCs): `git remote set-url origin git@github.com:Applied-Dynamics-Lab/franka-client.git`
      (done on this PC for franka-client and franka-server)
- [ ] Rename the local folder (optional; see the table below)

**Impact on current users**

| What | After the move |
|---|---|
| `git pull` / `push` on existing clones | Keep working: GitHub redirects the old URL (until someone creates a repo at the old name). Still run `git remote set-url origin git@github.com:Applied-Dynamics-Lab/<name>.git`. |
| Access | Individual collaborators move with the repo; teams of the old org do not. Users need access in Applied-Dynamics-Lab. |
| Issues, PRs, history, branches, stars | Move with the repo. Open PRs keep working. |
| Docs site | **Old links break**: GitHub Pages does not redirect. New URL `applied-dynamics-lab.github.io/<name>/` (`site_url`, `repo_url` in `zensical.toml`). |
| Actions | Repo secrets move; org secrets do not (none used today, check). |
| Renaming the local folder (optional) | `.pixi/`, `build_humble/`, `install_humble/` hold absolute paths: run `pixi install` and `pixi run -e humble build` again. The franka-server VS Code workspace points to `../../adl-ros2`. |
| franka-pc | Nothing: the server does not clone this repo. |
- [ ] Archive the remaining legacy packages at the same time (`franka_rim`, `robot_tasks`,
      `adg_ros2_utils`, …) on the archive branch, after checking nothing still imports them
      - `franka_rim` is already broken: 3 tests fail on API drift (`FrankaModel.fa`,
        `_build_model_message` arguments), 3 need `launch_pytest` (not in the env). Only
        `experiments/benchmarks/pose_traj_ik_example.py` uses it (for the URDF, with a fallback).

## 2b. Pixi environment without adl-python access

**Problem.** adl-python is a private submodule. Its four packages are path dependencies in the
root `[pypi-dependencies]`, so without access to it `pixi install` fails for everyone, even for
someone who only wants to move the arm.

**Who needs what** (imports in this repo):

| adl-python package | Used by |
|---|---|
| `experiment_logger` | `arm_client.recording` (`robot.record()`, `fr3 record`; imported lazily), `fr3_haptic`, rim-delays experiments |
| `pyrim`, `haptic_teleop` | `fr3_haptic`, rim-delays experiments only |
| `utilities` | `fr3_haptic`, rim-delays experiments only |

So the core client needs only `experiment_logger` (pure Python: numpy, mcap, foxglove-sdk, pandas).

**Checked (2026-12-04):** with all four adl-python packages blocked, `arm_client.robot`, `cli`,
`teleop` and `planning.kinematics` import fine. Only recording (`robot.record()`, `fr3 record`,
`examples/10_record.py`) needs `experiment_logger`. Making adl-python public is not an option.

**Proposal.**

- [x] `pyrim`, `haptic_teleop`, `utilities` and `fr3_haptic` moved to a `haptic` feature and
      environment (`pixi run -e haptic fr3_teleop` / `test-py`) (`702b2eb`). The adl-python
      packages are **git dependencies pinned to a commit** (`rev`), not paths into the submodule:
      pixi checks the lock of every environment, so a missing path broke `pixi install -e humble`
      for people without access (tested). `humble` and `haptic` share the solve group `humble`, so
      they have the same versions (`humble` unchanged but for the four packages). Cost: adl-python
      is no longer editable from the submodule; update it by changing `rev`.
  - [ ] At the waveguide merge: reconcile with its haptic feature split and `wg` env
  - [ ] Later (haptics update): the rim-delays analysis tools still read `experiment_logger` from
        the submodule by path (`tools/recompute_metrics.py`, `talk_figures.ipynb`); then decide
        whether to keep the submodule at all
- [x] Recording for users without access: **publish `experiment_logger` as its own public
      package** (decided 2026-12-04). Steps:
  - [x] Code read: nothing private; references to the adl-python monorepo reworded
  - [x] License: **MIT** (copyright "Applied Dynamics Lab")
  - [x] Repo prepared locally at `/usr/local/data/csirois/git/experiment-logger` (branch `main`,
        10 commits of history via `git subtree split` from adl-python `d6609e6`, tag `v0.1.0`):
        LICENSE, standalone README, `pyproject` metadata, `.gitignore`, GitHub Actions pytest on
        Python 3.10–3.12. Tests pass in a clean venv with PyPI dependencies (11 passed).
  - [x] Published: https://github.com/Applied-Dynamics-Lab/experiment-logger (`main`, `v0.1.0`)
  - [ ] PyPI later if needed (check the name is free)
  - [x] This repo: `experiment_logger = { git = "https://github.com/Applied-Dynamics-Lab/experiment-logger", tag = "v0.1.0" }`
        in the core dependencies, instead of the submodule path (lock: only that entry changed)
  - [ ] adl-python: depend on the new repo the same way and remove `packages/experiment_logger`
        (its `pixi.toml` has a path dependency on it today); fix its docs and the `franka_cim`
        name. Also: its `feat/rim-delays` branch has an `experiment_logger` change not on `dev`.
- [x] Verified (2026-12-08) on a fresh clone without the submodule, SSH blocked:
      `pixi install -e humble --locked`, build, `fr3 fk` / `ik` all work.
- [x] Getting-started: table of environments and which one needs adl-python access.

## 3. Client API and docs

### Done (on `feat/client-api`)

- [x] `robot.fk()`, `robot.ik()`, `robot.move_to_joints(q)` (limits checked before moving);
      `FR3Kinematics` without a robot; fix for durations truncated to whole seconds (`f60a77c`)
- [x] Browser teleop rewritten: drives `fr3_pose_controller` at 30 Hz with a deadband and
      workspace clipping, Hold / Snap / Home buttons (fixes the jitter) (`b914f44`)
- [x] `robot.record(name)` → `data/runs/<name>/` (MCAP + metadata, never overwrites) (`e006b04`)
- [x] `fr3` command: `status`, `home`, `move`, `move-joints`, `teleop`, `record`,
      `controllers`, `switch`, offline `fk` / `ik` (`9409638`)
- [x] Docs and examples: client docs page, README quick start, `examples/README.md`,
      `11_joints_and_kinematics.py` (`c1029a6`); CLAUDE.md split per directory (`9d0b14e`)

### Left

- [ ] Gripper commands in `fr3` (open / close / grasp) and in the docs
- [ ] Go through the remaining examples (`00`–`09`) and check them against the current API
- [ ] Getting-started guide tested by someone new to the robot
- [x] Docs page **Your own experiment** (`docs/franka-client/your-experiment.md`): in
      franka-client on a branch, or from your own repo with
      `pixi run --manifest-path <franka-client>/pixi.toml -e humble python ...` (tested: runs in
      your folder, sees the overlay); what to commit; analysis without ROS.
- [x] `experiments/_template/` (`run.py`: parameters at the top, one run per condition,
      summary after each run, session file; `analyze.py`; `.gitignore` for `data/`), tested
      end to end with a stand-in robot (`src/arm_client/test/test_experiment_template.py`)

## 4. Server (later — leave it alone for now)

- [ ] Linux user `csirois` → `franka` (user)
- [ ] ROS Humble → Jazzy (decoupled from the client: the client stays on Humble until then)
- [ ] Pixi environment on the server for reproducible versions
