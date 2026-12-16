# Printable targets

| File | What | Used by |
|---|---|---|
| `charuco_7x5_A4.pdf`, `charuco_7x5_Letter.pdf` | ChArUco board, 7x5 squares of 35 mm, 24.5 mm markers, `DICT_5X5_100` | camera calibration |
| `block_tags_A4.pdf`, `block_tags_Letter.pdf` | AprilTag 36h11, id 20 (+x face) and 21 (−x face), in 40, 32 and 24 mm | block tracking |

The targets are the same size on both papers: take the file for the paper in the printer.

## Print

1. Print at **100 % / Actual size** (never "Fit to page"), on matte paper.
2. Measure the 100 mm bar with a ruler. Not 100 mm: wrong print scale, print again.
3. Board: glue it flat on something stiff.
4. Tags: cut on the grey line, keep the white border. Stick each one centred on its face, UP towards the
   block's top while the block lies.

## Which tag

The black square plus its white border must fit on the face, so the square is at most 80 % of the block's height.

| Block height | Black square |
|---|---|
| 50 mm | 40 mm |
| 40 mm | 32 mm |
| 30 mm | 24 mm |

Lower blocks have no room for a tag that is seen reliably from 0.5-0.6 m.
Tags 20 and 21 of different size: give each one in `sizes`, e.g. `sizes: {20: 0.040, 21: 0.032}`.

## Set

In [`../detector.yaml`](../detector.yaml), in metres, measured on the print and the block:

- `marker_size` of `marker_poses`: the tag's black square
- `size_x` of `block`: the block between its two tag faces
- `square_size`, `marker_size` of `charuco`: only if the board is not 35 / 24.5 mm

## Use

Place the camera 0.5-0.6 m from the tag, about 20° off its normal, then:

```bash
pixi run -e humble fr3 calibrate intrinsics   # board in hand, no robot
pixi run -e humble fr3 calibrate extrinsics   # board on the robot hand, camera fixed
pixi run -e humble fr3 camera --detect        # block position and tilt in the base frame
```

Worst error in 200 rendered frames (best case: exact calibration, no blur; block 10 cm along x):

| Tag | 0.5 m, 20° | 0.6 m, 20° | 0.6 m, straight on |
|---|---|---|---|
| 40 mm | 1.1 mm | 1.7 mm | 6.0 mm |
| 32 mm | 1.5 mm | 3.2 mm | 6.9 mm |
| 24 mm | 1.8 mm | 2.9 mm | 12.1 mm |

Full procedure with the robot: [CAMERA_TEST.md](../../../experiments/pivot_sim2real/CAMERA_TEST.md).
