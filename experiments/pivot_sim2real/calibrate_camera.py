"""Stage 0b, camera extrinsics: eye-to-hand calibration with a tag on the hand.

    pixi run -e humble python experiments/pivot_sim2real/calibrate_camera.py           # asks before moving
    pixi run -e humble python experiments/pivot_sim2real/calibrate_camera.py --from-file $FRANKA_DATA_DIR/pivot_sim2real/calib_<stamp>.npz

A tag (CALIB_TAG_ID, CALIB_TAG_SIZE, the block's family) is fixed flat on the hand, facing the
camera at the center pose. The arm visits N_POSES poses around CENTER (positions ±POSITION_SPAN,
rotations up to ANGLE_SPAN_DEG about random axes) through joint_trajectory_controller; at each,
after SETTLE s, the tag corners of FRAMES_PER_POSE frames are averaged. The hand pose comes from
the kinematic model at the measured joints (`Robot.fk()`, the IK link). Then
`arm_client.perception.calibration.calibrate_eye_to_hand` solves the camera pose and the tag's
pose on the hand, and, if the residuals pass, writes configs/perception/extrinsics.yaml
(calibrated: true). The samples are saved in $FRANKA_DATA_DIR/pivot_sim2real/ (unset:
data/ here) to re-solve offline (--from-file).

Before: the block is off the table (the poses pass over its place), the camera streams
(`fr3 camera` shows the hand tag), the arm is free to move around CENTER.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from arm_client.paths import data_dir
from arm_client.perception import BlockTrackerConfig, CameraConfig, CameraExtrinsics, Intrinsics, TagDetector, make_camera
from arm_client.perception.calibration import CalibrationSample, calibrate_eye_to_hand, calibration_poses
from arm_client.perception.geometry import T_to_dict, default_extrinsics_path, make_T

# --- Parameters ---------------------------------------------------------------------------------
CALIB_TAG_ID = 10  # not one of the block's ids
CALIB_TAG_SIZE = 0.040  # (m) black-square edge, measured on the print
CALIB_TAG_FAMILY = None  # None: the block's family (configs/perception/block.yaml)
CENTER = (0.50, 0.0, 0.45)  # (m) IK link position at the center pose: in view, above the block's place
N_POSES = 16
POSITION_SPAN = 0.08  # (m) ± around CENTER
ANGLE_SPAN_DEG = 25.0  # rotations up to this, about random axes
SETTLE = 0.7  # (s) after each move, before the frames are taken
FRAMES_PER_POSE = 6
MAX_RMS_PX = 1.0  # accept the result below this reprojection error
# ... and this median tag position residual (one tag's pose vs the robot's prediction: dominated
# by the single tag's depth error, ~2-3 mm even on perfect synthetic data)
MAX_RESIDUAL_MM = 6.0
SEED = 0

HERE = Path(__file__).resolve().parent
DATA_DIR = data_dir(HERE.name, fallback=HERE / "data")  # $FRANKA_DATA_DIR/<this folder>; unset: ./data (ignored by git)


def collect(args) -> tuple[list[CalibrationSample], Intrinsics, dict]:
    from arm_client.robot import Pose, Robot
    from scipy.spatial.transform import Rotation

    family = CALIB_TAG_FAMILY or BlockTrackerConfig.from_yaml().tag_family
    camera_config = CameraConfig.from_yaml(source=args.source)
    camera = make_camera(camera_config, detector=TagDetector(family, ids=[CALIB_TAG_ID]).detect)
    robot = Robot(namespace="fr3")
    robot.wait_until_ready()
    camera.start()
    camera.wait_until_ready()

    R_center = robot.fk(robot.config.home_config).orientation.as_matrix()  # home orientation
    poses = calibration_poses(np.asarray(CENTER), R_center, N_POSES, POSITION_SPAN, ANGLE_SPAN_DEG, SEED)
    if not args.yes:
        input(f"{len(poses)} poses around {CENTER} (±{POSITION_SPAN * 100:.0f} cm, ±{ANGLE_SPAN_DEG:.0f}°) "
              f"via joint_trajectory_controller, tag {family} id {CALIB_TAG_ID}. Block off the table? "
              "Enter to start, Ctrl-C to cancel. ")
    samples, q_seed = [], np.asarray(robot.config.home_config)
    intrinsics = None
    try:
        for i, T in enumerate(poses):
            try:
                q = robot.ik(pose=Pose(T[:3, 3], Rotation.from_matrix(T[:3, :3])), q_seed=q_seed)
            except Exception as e:  # unreachable: skip
                print(f"pose {i}: no IK ({e}), skipped")
                continue
            robot.move_to_joints(q)
            q_seed = q
            time.sleep(SETTLE)
            corners, last = [], None
            deadline = time.monotonic() + 3.0
            while len(corners) < FRAMES_PER_POSE and time.monotonic() < deadline:
                sample = camera.wait_for_sample(timeout=0.5, newer_than=last)
                if sample is None:
                    continue
                last = sample
                if sample.result:
                    corners.append(sample.result[0].corners)
                    intrinsics = sample.frame.intrinsics
            if len(corners) < FRAMES_PER_POSE // 2:
                print(f"pose {i}: tag seen in {len(corners)} frames, skipped")
                continue
            ee = robot.fk()
            samples.append(CalibrationSample(make_T(ee.orientation, ee.position), np.median(corners, axis=0)))
            print(f"pose {i}: ok ({len(corners)} frames)")
        robot.home()
    finally:
        camera.stop()
        robot.shutdown()
    if intrinsics is None:
        raise RuntimeError("the calibration tag was never seen")
    meta = {"tag_family": family, "tag_id": CALIB_TAG_ID, "tag_size": CALIB_TAG_SIZE, "source": camera_config.source}
    return samples, intrinsics, meta


def save(path: Path, samples, intrinsics: Intrinsics, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, T_base_ee=np.stack([s.T_base_ee for s in samples]), corners=np.stack([s.corners for s in samples]),
             K=intrinsics.K, dist=intrinsics.dist, size=[intrinsics.width, intrinsics.height], meta=np.array(meta, dtype=object))


def load(path: Path):
    data = np.load(path, allow_pickle=True)
    w, h = (int(v) for v in data["size"])
    intrinsics = Intrinsics(K=data["K"], dist=data["dist"], width=w, height=h)
    samples = [CalibrationSample(T, c) for T, c in zip(data["T_base_ee"], data["corners"])]
    return samples, intrinsics, data["meta"].item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--from-file", type=Path, help="re-solve saved samples (no robot)")
    parser.add_argument("--source", choices=["usb", "ros"], default=None, help="camera source (default: config)")
    parser.add_argument("-y", "--yes", action="store_true", help="do not ask before moving or writing")
    parser.add_argument("--output", type=Path, default=None, help="extrinsics file (default: configs/perception/extrinsics.yaml)")
    args = parser.parse_args()

    if args.from_file:
        samples, intrinsics, meta = load(args.from_file)
        source_file = args.from_file
    else:
        samples, intrinsics, meta = collect(args)
        source_file = DATA_DIR / f"calib_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
        save(source_file, samples, intrinsics, meta)
        print(f"samples saved: {source_file}")

    result = calibrate_eye_to_hand(samples, intrinsics, meta["tag_size"])
    print(f"{len(samples)} samples: {result.summary()}")
    print("per-sample RMS [px]:", np.round(result.sample_rms_px, 2).tolist())
    ok = result.rms_px <= MAX_RMS_PX and np.median(result.position_residual_mm) <= MAX_RESIDUAL_MM
    if not ok:
        print(f"NOT written: above the limits ({MAX_RMS_PX} px, {MAX_RESIDUAL_MM} mm). Check the tag size, "
              "that the tag is flat and rigid, and drop bad samples (per-sample RMS).")
        return
    if not args.yes and input("write the extrinsics? [y/N] ").strip().lower() != "y":
        return
    extrinsics = CameraExtrinsics(
        result.T_base_cam,
        calibrated=True,
        info={
            "method": "eye-to-hand, experiments/pivot_sim2real/calibrate_camera.py",
            "samples": len(samples),
            "samples_file": str(source_file),
            "rms_px": round(result.rms_px, 3),
            "residual_mm_median": round(float(np.median(result.position_residual_mm)), 2),
            "residual_mm_max": round(float(result.position_residual_mm.max()), 2),
            "T_ee_tag": T_to_dict(result.T_ee_tag),
            "intrinsics": {"fx": intrinsics.fx, "fy": intrinsics.fy, "cx": intrinsics.cx, "cy": intrinsics.cy,
                           "width": intrinsics.width, "height": intrinsics.height},
            **meta,
        },
    )
    header = "# Camera optical frame (x right, y down, z forward) in the robot base frame.\n# Written by experiments/pivot_sim2real/calibrate_camera.py.\n"
    path = extrinsics.to_yaml(args.output or default_extrinsics_path(), header=header)
    print(f"written: {path}")


if __name__ == "__main__":
    main()
