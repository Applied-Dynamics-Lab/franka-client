# Camera test (stage 0b): checklist

Camera fixed, looking along the base x axis at the block's side face, about 0.5 m away. All commands
run in WSL from the checkout of `feat/aruco-pose-estimation` (`main` does not have them yet):

```bash
cd ~/ros2_ws/src/franka-client/.claude/worktrees/aruco-pose-estimation
```

Pass criteria: [SIM2REAL_PLAN.md](../../SIM2REAL_PLAN.md) §4.

## 1. Prepare (no robot)

- [ ] Print `charuco_7x5_A4.pdf` and `block_tags_A4.pdf` at 100 %, matte. The 100 mm bars must measure 100 mm.
- [ ] Glue the ChArUco board flat on something stiff. Stick tag 20 on the block's +x face, 21 on −x:
      centred, UP towards the top while the block lies.
- [ ] Measure and fill in `configs/perception/detector.yaml`: `marker_size` (tag's black square),
      `size_x` (block size between the two tag faces), `square_size` / the charuco `marker_size` if the print is off.
- [ ] Fix the camera. **If it moves after step 3, redo step 3.**

## 2. Camera (no robot)

- [ ] Windows, admin PowerShell: `usbipd list`, then `usbipd attach --wsl --busid <id>`
- [ ] `pixi run -e humble fr3 camera --seconds 10` → ~28 Hz, window shows the scene
- [ ] `pixi run -e humble fr3 camera --detect` → tag outlined with axes, "no T_base_cam yet" in the terminal

## 3. Camera pose in the robot base (robot needed)

- [ ] Robot on, joints unlocked, FCI active, server running (`docs/getting-started.md`), then
      `pixi run -e humble fr3 status`
- [ ] Fix the ChArUco board rigidly to the hand, facing the camera. It must not slip.
- [ ] Terminal A, **first**: `pixi run -e humble fr3 calibrate extrinsics`
- [ ] Terminal B, then: `pixi run -e humble fr3 teleop` → http://localhost:8080
- [ ] 15 poses: move with B, let the arm stop, Enter in A. Spread over the workspace, tilt the hand
      20-30° about at least two axes. Hand on the E-stop.
- [ ] Residual ≤ 3 mm and ≤ 1° → save (`y`). Larger: the board slipped or the poses are too alike; redo.

While B moves the arm run **no other** `fr3` robot command (`status`, `record`, ...): each one
republishes the pose it first saw and pulls the arm back. `calibrate extrinsics` does not.

## 4. Block in the base frame (robot still)

`pixi run -e humble fr3 camera --detect --no-window --seconds 20` prints position, tilt, their spread
and how many frames saw the block. Run it once per row:

| Block | Expected | Measured x, y, z [mm] | tilt [°] | std | seen | latency [ms] |
|---|---|---|---|---|---|---|
| lying, start pose | touch-off / ruler, tilt 0 | | | | | |
| moved 100 mm along y (ruler) | y changes by 100 | | | | | |
| on a known wedge, +y side up | + wedge angle | | | | | |
| standing | ±90° | | | | | |
| fingertip in front of the −y face | still seen | | | | | |

Latency may read `n/a`: over USB/IP many frame stamps are ahead of the clock and are not counted.
Best case to compare with (rendered frames, 20 cm block, 0.5 m): 95 % of frames within 1.5 mm and 0.05°,
worst 4 mm.

- [ ] Position ±3 mm, tilt ±1°. Jumps of several mm between frames: pose flip, move the camera closer.
- [ ] Commit `configs/perception/calibration.yaml` and `detector.yaml`.
