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

## 2. Rename the repo

- [ ] Settle the name: **franka-client** (chosen) vs `franka_cim` (written in
      `external/adl-python/CLAUDE.md`). Make both repos agree.
- [ ] Rename on GitHub; update remotes, README, docs site, CLAUDE.md, pixi project name
- [ ] Archive the remaining legacy packages at the same time (`franka_rim`, `robot_tasks`,
      `adg_ros2_utils`, …) on the archive branch, after checking nothing still imports them
      - `franka_rim` is already broken: 3 tests fail on API drift (`FrankaModel.fa`,
        `_build_model_message` arguments), 3 need `launch_pytest` (not in the env). Only
        `experiments/benchmarks/pose_traj_ik_example.py` uses it (for the URDF, with a fallback).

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

## 4. Server (later — leave it alone for now)

- [ ] Linux user `csirois` → `franka` (user)
- [ ] ROS Humble → Jazzy (decoupled from the client: the client stays on Humble until then)
- [ ] Pixi environment on the server for reproducible versions
