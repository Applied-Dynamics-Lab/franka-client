# Camera test (stage 0b): checklist

Camera fixed, 0.5-0.6 m from the block's side (±x) face and about 20° off its normal (from above or
from the side, wherever the arm and fingertip do not hide the tag). Straight on is the worst view of a
flat tag. All commands run from the root of a checkout that has `fr3 calibrate extrinsics`.

Pass criteria: [SIM2REAL_PLAN.md](../../SIM2REAL_PLAN.md) §4.

## 1. Prepare (no robot)

- [ ] Print the ChArUco board and the block tags, A4 or Letter:
      [configs/perception/targets/](../../configs/perception/targets/README.md) (tag size per block height there).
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
- [ ] Fix the ChArUco board rigidly to the hand, facing the camera, guiding buttons free. It must not slip.
- [ ] Move the arm by hand: first turn off the controller that holds it, so the server only reads the state.
      `pixi run -e humble fr3 controllers` shows which one is active; put its name here (keep the broadcasters):

      ```bash
      pixi run -e humble ros2 control set_controller_state <active controller> inactive -c /fr3/controller_manager
      ```
- [ ] Press the guiding buttons, move the arm a little, let go. Run `pixi run -e humble fr3 status` before and
      after: the joints must change. If they do not, or it times out, use `fr3 teleop` (below).
- [ ] `pixi run -e humble fr3 calibrate extrinsics`
- [ ] 15 poses: guide the arm, **let go of the buttons**, Enter. Spread over the workspace, tilt the hand
      20-30° about at least two axes.
- [ ] Residual ≤ 3 mm and ≤ 1° → save (`y`). Larger: the board slipped or the poses are too alike; redo.

- [ ] Let go of the arm, then give it back to a controller: `pixi run -e humble fr3 switch fr3_pose_controller`

Without hand guiding: leave the controller on, start `fr3 calibrate extrinsics` **first**, then in a second
terminal `pixi run -e humble fr3 teleop` → http://localhost:8080, hand on the E-stop.
While teleop moves the arm run **no other** `fr3` robot command (`status`, `record`, ...): each one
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
Best case to compare with (rendered frames, 40 mm tag, block 10 cm along x, exact calibration, view 20°
from above): 95 % of frames within 0.7 mm and 0.1° at 0.5 m, 0.9 mm and 0.1° at 0.6 m; worst 1.7 mm.

- [ ] Position ±3 mm, tilt ±1°. Jumps of several mm between frames: pose flip, view the tag
      at more of an angle (then redo step 3).
- [ ] Commit `configs/perception/calibration.yaml` and `detector.yaml`.
