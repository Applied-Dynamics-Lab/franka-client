"""``fr3``: run the robot from a terminal.

    fr3 status                          where the robot is, which controller runs
    fr3 home                            move to the home joints
    fr3 move 0.4 0.0 0.3                move the end effector to a position [m] (keeps orientation)
    fr3 move 0.4 0.0 0.3 --rpy 180 0 0  ... and an orientation (roll, pitch, yaw in degrees)
    fr3 move-joints 0 -45 0 -135 0 90 45 --deg
    fr3 teleop                          drag a gizmo in the browser (http://localhost:8080)
    fr3 record --name trial             record the robot's state until Ctrl-C
    fr3 controllers                     list the controllers and their state
    fr3 switch fr3_pose_controller      activate a controller

    fr3 fk 0 -45 0 -135 0 90 45 --deg   end-effector pose at these joints (no robot needed)
    fr3 ik 0.4 0.0 0.3 --rpy 180 0 0    joints that reach this pose (no robot needed)
    fr3 camera [--source usb|ros]       camera preview: frames, rate, latency (no robot needed)
    fr3 camera --detect                 ... with the AprilTags drawn and the block pose in the base frame
    fr3 calibrate intrinsics            camera intrinsics from the ChArUco board (no robot needed)
    fr3 calibrate extrinsics            fixed camera's pose in the robot base frame (board on the hand)

Motion commands print the target and wait for Enter; ``--yes`` skips that.
``fr3 <command> --help`` lists each command's options.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

__all__ = ["main"]

DEFAULT_NAMESPACE = "fr3"


# -- formatting -------------------------------------------------------------------------------


def format_joints(q, degrees: bool = True) -> str:
    q = np.asarray(q, dtype=float)
    values = np.degrees(q) if degrees else q
    unit = "deg" if degrees else "rad"
    return "[" + ", ".join(f"{v:7.2f}" for v in values) + f"] {unit}"


def format_pose(position, orientation: Rotation) -> str:
    roll, pitch, yaw = orientation.as_euler("xyz", degrees=True)
    x, y, z = np.asarray(position, dtype=float)
    return f"position [{x:.4f}, {y:.4f}, {z:.4f}] m, rpy [{roll:.1f}, {pitch:.1f}, {yaw:.1f}] deg"


def parse_joints(values: Sequence[float], degrees: bool) -> np.ndarray:
    q = np.asarray(values, dtype=float)
    return np.radians(q) if degrees else q


def rpy_rotation(rpy: Sequence[float] | None) -> Rotation | None:
    return None if rpy is None else Rotation.from_euler("xyz", rpy, degrees=True)


# -- robot ------------------------------------------------------------------------------------


def connect(namespace: str):
    """A ready `Robot`. Imported here so ``fr3 fk``/``ik``/``--help`` start without ROS."""
    from arm_client.robot import Robot

    robot = Robot(namespace=namespace)
    robot.wait_until_ready(timeout=5.0)
    return robot


def confirm(message: str, assume_yes: bool, read: Callable[[str], str] = input) -> bool:
    """Print what is about to happen; True if the operator presses Enter (or ``--yes``)."""
    print(message)
    if assume_yes:
        return True
    try:
        answer = read("Press Enter to go, anything else to cancel: ")
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer.strip() == ""


# -- commands ---------------------------------------------------------------------------------


def cmd_status(args, robot) -> int:
    pose = robot.end_effector_pose
    print(f"controller : {robot.controller_switcher_client.get_active_controller()}")
    print(f"joints     : {format_joints(robot.q)}")
    print(f"end effector {format_pose(pose.position, pose.orientation)}")
    try:
        wrench = robot.end_effector_external_wrench
        force = np.asarray(wrench["force"], dtype=float)
        print(f"ext. force : [{force[0]:.2f}, {force[1]:.2f}, {force[2]:.2f}] N")
    except (RuntimeError, KeyError, TypeError):
        pass
    print(f"homed      : {robot.is_homed()}")
    return 0


def cmd_home(args, robot) -> int:
    q = np.asarray(robot.config.home_config, dtype=float)
    if not confirm(f"Home: joints {format_joints(robot.q)} -> {format_joints(q)}", args.yes):
        return 1
    robot.home(time_to_home=args.duration)
    return 0


def cmd_move_joints(args, robot) -> int:
    q = parse_joints(args.q, args.deg)
    if not confirm(f"Move joints: {format_joints(robot.q)} -> {format_joints(q)}", args.yes):
        return 1
    robot.move_to_joints(q, duration=args.duration, max_joint_speed=args.speed)
    return 0


def cmd_move(args, robot) -> int:
    from arm_client.robot import Pose

    current = robot.end_effector_pose
    orientation = rpy_rotation(args.rpy) or current.orientation
    target = Pose(np.asarray(args.position, dtype=float), orientation)
    q = robot.ik(pose=target)  # raises before anything moves if the pose cannot be reached
    message = (
        f"Move end effector:\n  from {format_pose(current.position, current.orientation)}\n"
        f"  to   {format_pose(target.position, target.orientation)}\n"
        f"  joints {format_joints(q)}"
    )
    if not confirm(message, args.yes):
        return 1
    robot.controller_switcher_client.switch_controller("joint_trajectory_controller")
    robot.move_to(pose=target, speed=args.speed)
    reached = robot.end_effector_pose
    print(f"Reached {format_pose(reached.position, reached.orientation)}")
    return 0


def cmd_teleop(args, robot) -> int:
    from arm_client.teleop import ViserTeleop, ViserTeleopConfig

    teleop = ViserTeleop(robot, ViserTeleopConfig(rate_hz=args.rate))
    teleop.start()
    print("Teleoperation running: open http://localhost:8080 (Ctrl-C to stop)")
    try:
        teleop.wait()
    except KeyboardInterrupt:
        print()
    finally:
        teleop.stop()
    return 0


def cmd_record(args, robot) -> int:
    import time

    run = robot.record(args.name, output_dir=args.output_dir, rate_hz=args.rate, notes=args.notes,
                       robot_state=args.robot_state)
    with run:
        print("Recording (Ctrl-C to stop)" + (f" for {args.seconds:g} s" if args.seconds else ""))
        try:
            if args.seconds:
                time.sleep(args.seconds)
            else:
                while True:
                    time.sleep(0.5)
        except KeyboardInterrupt:
            print()
    print(f"Recorded {run.summary()} -> {run.run_dir}")
    return 0


def cmd_controllers(args, robot) -> int:
    for controller in robot.controller_switcher_client.get_controller_list():
        print(f"{controller.state:>12}  {controller.name}")
    return 0


def cmd_switch(args, robot) -> int:
    robot.controller_switcher_client.switch_controller(args.controller)
    print(f"Active: {robot.controller_switcher_client.get_active_controller()}")
    return 0


def cmd_fk(args, robot=None) -> int:
    from arm_client.planning.kinematics import FR3Kinematics

    position, orientation = FR3Kinematics().fk(parse_joints(args.q, args.deg))
    print(format_pose(position, orientation))
    return 0


def _block_text(block) -> str:
    if block is None:
        return "block not seen"
    x, y, z = 1e3 * block.T_base_block[:3, 3]
    return f"block x {x:.1f} y {y:.1f} z {z:.1f} mm (base), tilt {np.rad2deg(block.tilt):.2f} deg"


def _block_summary(blocks: list) -> str:
    """Mean, spread and dropouts of the block over a run (meaningful while it does not move)."""
    seen = [b for b in blocks if b is not None]
    text = f"block seen in {len(seen)}/{len(blocks)} frames"
    if seen:
        p = 1e3 * np.array([b.T_base_block[:3, 3] for b in seen])
        tilt = np.rad2deg([b.tilt for b in seen])
        text += (f"\n  position {np.array2string(p.mean(0), precision=1, floatmode='fixed')} mm, "
                 f"std {np.array2string(p.std(0), precision=2, floatmode='fixed')} mm"
                 f"\n  tilt {tilt.mean():.2f} deg, std {tilt.std():.2f} deg")
    return text


def cmd_camera(args, robot=None) -> int:
    import os
    import time

    from arm_client.perception import Camera, CameraConfig, make_detector, make_source
    from arm_client.perception.calibration import CameraCalibration
    from arm_client.perception.markers import draw_features

    detector = None
    if args.detect:
        try:
            located = CameraCalibration.load().has_extrinsics
            detector = make_detector(args.detector, branches={"block"} if located else ())
            if not located:
                print("no T_base_cam yet (fr3 calibrate extrinsics): tags in the camera frame only, no block pose")
        except (OSError, ValueError) as e:
            print(f"fr3 camera: {e}", file=sys.stderr)
            return 1
    try:
        config = CameraConfig.from_yaml(args.config, source=args.source)
        camera = Camera(make_source(config), detector=detector)
        camera.start()
    except (OSError, ValueError, RuntimeError) as e:
        print(f"fr3 camera: {e}", file=sys.stderr)
        return 1
    show = not args.no_window and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if show:
        import cv2
    print(f"camera source: {config.source} ({'window, q/Esc to quit' if show else 'no window, Ctrl-C to quit'})")
    start = last_print = time.monotonic()
    blocks, last_frame = [], None  # one entry per processed frame, None when the block is not seen
    try:
        sample = camera.wait_until_ready(timeout=args.timeout)
        intr = sample.frame.intrinsics
        print(f"{intr.width}x{intr.height}, fx {intr.fx:.1f} fy {intr.fy:.1f} cx {intr.cx:.1f} cy {intr.cy:.1f}")
        while args.seconds is None or time.monotonic() - start < args.seconds:
            now = time.monotonic()
            sample = camera.latest()
            if sample.frame is not last_frame and sample.result is not None and "block" in sample.result:
                blocks.append(sample.result["block"])
            last_frame = sample.frame
            if now - last_print >= 1.0:
                print(camera.stats().summary())
                if blocks:
                    print("  " + _block_text(blocks[-1]))
                result = camera.latest().result if detector is not None else None
                if result is not None and not show:
                    print("  " + (", ".join(f"id {p.id}: {np.linalg.norm(p.T_cam_marker[:3, 3]):.3f} m"
                                            for p in result.get("marker_poses", [])) or "no markers"))
                last_print = now
            if show:
                if detector is not None and sample.result is not None:
                    image = draw_features(sample.frame.image, sample.result, sample.frame.intrinsics)
                else:
                    image = sample.frame.image.copy()
                cv2.putText(image, camera.stats().summary().split(", dropped")[0], (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                if blocks:
                    cv2.putText(image, _block_text(blocks[-1]), (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("fr3 camera", image)
                if cv2.waitKey(15) & 0xFF in (ord("q"), 27):
                    break
            else:
                time.sleep(0.005)
    except TimeoutError as e:
        print(f"fr3 camera: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
        if show:
            cv2.destroyAllWindows()
    if blocks:
        print(_block_summary(blocks))
    return 0


def cmd_ik(args, robot=None) -> int:
    from arm_client.planning.kinematics import FR3Kinematics
    from arm_client.robot_config import FR3Config

    kinematics = FR3Kinematics()
    seed = parse_joints(args.seed, args.deg) if args.seed is not None else np.asarray(FR3Config().home_config)
    orientation = rpy_rotation(args.rpy) or kinematics.fk(seed)[1]
    solution = kinematics.ik(args.position, orientation, seed)
    print(f"joints {format_joints(solution.q, degrees=args.deg)}")
    print(f"error  {1e3 * solution.position_error:.2f} mm, {np.degrees(solution.rotation_error):.2f} deg")
    if not solution.success:
        print("Not reachable: the closest joints found are above.", file=sys.stderr)
        return 1
    return 0


# -- parser -----------------------------------------------------------------------------------

# Commands that do not need the robot
def _charuco_stage(path=None, calibration=None):
    """The `charuco` stage of the detector config (configs/perception/detector.yaml)."""
    import yaml

    from arm_client.perception.detection import default_detector_path, detector_from_dict

    with open(path or default_detector_path()) as f:
        stages = (yaml.safe_load(f) or {}).get("stages") or []
    # only the board: the tracking stages need marker sizes and the apriltag library
    entries = [s for s in stages if s.get("type") == "charuco"]
    if not entries:
        raise ValueError(f"no `type: charuco` stage in {path or default_detector_path()}")
    return detector_from_dict({"stages": entries[:1]}, branches={"calibration"}, calibration=calibration).stages[0]


def cmd_calibrate_intrinsics(args, robot=None) -> int:
    """Collect distinct ChArUco views from the camera, solve K and distortion, save on request."""
    import os
    import time

    import cv2

    from arm_client.perception import Camera, CameraConfig, Pipeline, make_source
    from arm_client.perception.calibration import CameraCalibration, IntrinsicCalibration

    try:
        stage = _charuco_stage(args.detector)
    except (OSError, ValueError, TypeError) as e:
        print(f"fr3 calibrate: {e}", file=sys.stderr)
        return 1
    if args.print_board:
        cv2.imwrite(args.print_board, stage.board_image())
        print(f"board written to {args.print_board}; print at 100 % and measure a square")
        return 0
    try:
        config = CameraConfig.from_yaml(args.config, source=args.source)
        camera = Camera(make_source(config), detector=Pipeline([stage]))
        camera.start()
    except (OSError, ValueError, RuntimeError) as e:
        print(f"fr3 calibrate: {e}", file=sys.stderr)
        return 1
    show = not args.no_window and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    calib = IntrinsicCalibration(min_views=args.views)
    print(f"move the board (or the camera) through {args.views} different views: near/far, tilted, corners "
          f"of the image; {'q/Esc' if show else 'Ctrl-C'} to stop")
    last = None
    next_offer = 0.0
    try:
        camera.wait_until_ready(timeout=args.timeout)
        while calib.n_views < args.views:
            sample = camera.wait_for_sample(timeout=1.0, newer_than=last)
            if sample is None:
                continue
            last = sample
            view = sample.result["board"]
            if time.monotonic() >= next_offer and calib.add(view):
                next_offer = time.monotonic() + args.interval
                print(f"view {calib.n_views}/{args.views}: {len(view.ids)} corners")
            if show:
                image = sample.frame.image.copy()
                if image.ndim == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                if view is not None:
                    cv2.aruco.drawDetectedCornersCharuco(image, view.corners.reshape(-1, 1, 2), view.ids.reshape(-1, 1))
                text = f"kept {calib.n_views}/{args.views}" + ("" if view is not None else "  (no board)")
                cv2.putText(image, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("fr3 calibrate intrinsics", image)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except TimeoutError as e:
        print(f"fr3 calibrate: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
        if show:
            cv2.destroyAllWindows()
    try:
        result = calib.solve(fix_k3=not args.free_k3)
    except ValueError as e:
        print(f"fr3 calibrate: {e}", file=sys.stderr)
        return 1
    np.set_printoptions(precision=4, suppress=True)
    print(f"rms reprojection error {result.rms:.3f} px over {calib.n_views} views, {result.width}x{result.height}")
    print(f"K =\n{result.K}\ndist = {result.dist}")
    try:
        old = CameraCalibration.load()
    except (OSError, ValueError):
        old = CameraCalibration()
    if not args.yes and input("save to configs/perception/calibration.yaml? [y/N] ").strip().lower() != "y":
        print("not saved")
        return 0
    if old.has_extrinsics:
        print("warning: T_base_cam was calibrated with the old intrinsics; redo fr3 calibrate extrinsics")
    result.T_base_cam, result.hand_eye_residual, result.serial = old.T_base_cam, old.hand_eye_residual, old.serial
    print(f"saved {result.save()}")
    return 0


def _pose_matrix(pose) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = pose.orientation.as_matrix(), pose.position
    return T


def _fresh_sample(camera, after: float, n: int = 2, timeout: float = 3.0):
    """The `n`-th distinct frame received (monotonic clock) after `after`, or None on timeout."""
    import time

    last, seen, deadline = None, 0, time.monotonic() + timeout
    while seen < n and time.monotonic() < deadline:
        sample = camera.wait_for_sample(timeout=1.0, newer_than=last)
        if sample is None:
            continue  # keep `last`: with newer_than=None the same frame would come back and count twice
        last = sample
        if sample.frame.received > after:
            seen += 1
    return last if seen == n else None


def _hand_moved(a, b) -> str | None:
    moved = np.linalg.norm(b.position - a.position)
    turned = np.rad2deg((b.orientation * a.orientation.inv()).magnitude())
    return f"{1e3 * moved:.1f} mm, {turned:.1f} deg" if moved > 1e-3 or turned > 0.5 else None


def cmd_calibrate_extrinsics(args, robot) -> int:
    """Board fixed on the hand, camera fixed: at each hand pose (moved by the operator), pair the
    hand pose from the robot model with the board pose from the camera; solve T_base_cam."""
    import time

    from arm_client.perception import Camera, CameraConfig, Pipeline, make_source
    from arm_client.perception.calibration import CameraCalibration, HandEyeCalibration

    # this command only reads: a Robot republishes the first pose it saw at 100 Hz, which would pull
    # the arm back while `fr3 teleop` moves it from another terminal
    robot.set_target_streaming(True)
    try:
        calibration = CameraCalibration.load(args.calibration)
    except (OSError, ValueError) as e:
        print(f"fr3 calibrate: {e}", file=sys.stderr)
        return 1
    if not calibration.has_intrinsics:
        print("fr3 calibrate: no camera intrinsics yet: run fr3 calibrate intrinsics first", file=sys.stderr)
        return 1
    try:
        stage = _charuco_stage(args.detector, calibration=calibration)
        camera = Camera(make_source(CameraConfig.from_yaml(args.config, source=args.source)), detector=Pipeline([stage]))
        camera.start()
    except (OSError, ValueError, TypeError, RuntimeError) as e:
        print(f"fr3 calibrate: {e}", file=sys.stderr)
        return 1
    he = HandEyeCalibration(min_poses=min(args.poses, 10))
    print("board fixed on the hand. Move the hand (by hand, or `fr3 teleop` in another terminal) to a\n"
          "new pose, board facing the camera, tilted differently each time; hold still and press Enter.")
    try:
        robot.wait_until_ready()
        camera.wait_until_ready(timeout=args.timeout)
        while he.n_poses < args.poses:
            if input(f"pose {he.n_poses + 1}/{args.poses}: Enter to capture, q to stop ").strip().lower() == "q":
                break
            asked, first = time.time(), robot.fk()
            time.sleep(0.2)
            second = robot.fk()
            if robot.get_state_update_times()["joint"] < asked:  # fk() would return the old pose, "still"
                print("  no new joint positions from the robot: is the server still running? try again")
                continue
            after = time.monotonic()
            # frames that arrived after the hand stopped (arrival clock: the capture stamp is not trusted)
            sample = None if _hand_moved(first, second) else _fresh_sample(camera, after)
            moved = _hand_moved(first, second) or _hand_moved(second, robot.fk())
            if moved:
                print(f"  the hand moved ({moved}): hold still, try again")
                continue
            view = sample.result["board"] if sample is not None else None
            if view is None or view.T_cam_board is None:
                print("  board not seen: turn it towards the camera, try again")
                continue
            he.add(_pose_matrix(second), view.T_cam_board)
            print(f"  kept: {len(view.ids)} corners, board at {np.round(view.T_cam_board[:3, 3], 3)} m from the camera")
    except (TimeoutError, KeyboardInterrupt) as e:
        if isinstance(e, TimeoutError):
            print(f"fr3 calibrate: {e}", file=sys.stderr)
            return 1
    finally:
        camera.stop()
    try:
        T_base_cam, residual = he.solve()
    except ValueError as e:
        print(f"fr3 calibrate: {e}", file=sys.stderr)
        return 1
    np.set_printoptions(precision=4, suppress=True)
    print(f"T_base_cam =\n{T_base_cam}\nresidual: {residual['position_mm']:.1f} mm, {residual['rotation_deg']:.2f} deg "
          f"over {he.n_poses} poses")
    if not args.yes and input("save to the calibration file? [y/N] ").strip().lower() != "y":
        print("not saved")
        return 0
    calibration.T_base_cam, calibration.hand_eye_residual = T_base_cam, residual
    print(f"saved {calibration.save(args.calibration)}")
    return 0


OFFLINE = {"fk", "ik", "camera"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fr3", description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.split("\n")[2:]),
    )
    parser.add_argument("--namespace", default=DEFAULT_NAMESPACE, help="ROS namespace of the robot (default: fr3)")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    def add(name: str, func, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.set_defaults(func=func)
        return p

    add("status", cmd_status, "Print the joints, end-effector pose and active controller")

    p = add("home", cmd_home, "Move to the home joints (joint_trajectory_controller)")
    p.add_argument("--duration", type=float, default=None, help="duration of the move [s] (default: config)")
    p.add_argument("-y", "--yes", action="store_true", help="do not ask before moving")

    p = add("move-joints", cmd_move_joints, "Move to joint positions (joint_trajectory_controller)")
    p.add_argument("q", type=float, nargs=7, help="7 joint positions [rad, or deg with --deg]")
    p.add_argument("--deg", action="store_true", help="joint positions in degrees")
    p.add_argument("--duration", type=float, default=None, help="duration of the move [s]")
    p.add_argument("--speed", type=float, default=0.3, help="average speed of the joint that moves most [rad/s]")
    p.add_argument("-y", "--yes", action="store_true", help="do not ask before moving")

    p = add("move", cmd_move, "Move the end effector to a pose (IK + joint_trajectory_controller)")
    p.add_argument("position", type=float, nargs=3, metavar=("X", "Y", "Z"), help="position in the base frame [m]")
    p.add_argument("--rpy", type=float, nargs=3, metavar=("R", "P", "Y"), help="orientation [deg]; default: keep")
    p.add_argument("--speed", type=float, default=0.05, help="end-effector speed [m/s]")
    p.add_argument("-y", "--yes", action="store_true", help="do not ask before moving")

    p = add("teleop", cmd_teleop, "Drag a gizmo in the browser; the robot follows (fr3_pose_controller)")
    p.add_argument("--rate", type=float, default=30.0, help="target rate [Hz]")

    p = add("record", cmd_record, "Record the robot's state to data/runs/<name>/ until Ctrl-C")
    p.add_argument("--name", default=None, help="run name (default: run_<date>_<time>)")
    p.add_argument("--output-dir", default="data/runs", help="where runs are written")
    p.add_argument("--rate", type=float, default=100.0, help="samples per second per stream")
    p.add_argument("--seconds", type=float, default=None, help="stop after this long (default: Ctrl-C)")
    p.add_argument("--notes", default="", help="free text stored with the run")
    p.add_argument("--robot-state", action="store_true", help="also record the full FrankaRobotState")

    add("controllers", cmd_controllers, "List the controllers and their state")
    p = add("switch", cmd_switch, "Activate a controller")
    p.add_argument("controller", help="e.g. fr3_pose_controller, joint_trajectory_controller, osc_controller")

    p = add("fk", cmd_fk, "End-effector pose at joint positions (no robot needed)")
    p.add_argument("q", type=float, nargs=7, help="7 joint positions [rad, or deg with --deg]")
    p.add_argument("--deg", action="store_true", help="joint positions in degrees")

    p = add("ik", cmd_ik, "Joint positions that reach a pose (no robot needed)")
    p.add_argument("position", type=float, nargs=3, metavar=("X", "Y", "Z"), help="position in the base frame [m]")
    p.add_argument("--rpy", type=float, nargs=3, metavar=("R", "P", "Y"), help="orientation [deg]; default: home's")
    p.add_argument("--seed", type=float, nargs=7, help="joints to start from (default: home)")
    p.add_argument("--deg", action="store_true", help="--seed and the result in degrees")

    p = add("camera", cmd_camera, "Camera preview: frames, rate and latency (no robot needed)")
    p.add_argument("--source", choices=["usb", "ros"], default=None, help="frame source (default: the config's)")
    p.add_argument("--config", default=None, help="camera config (default: configs/perception/camera.yaml)")
    p.add_argument("--seconds", type=float, default=None, help="stop after this long (default: q / Ctrl-C)")
    p.add_argument("--timeout", type=float, default=5.0, help="wait this long for the first frame [s]")
    p.add_argument("--no-window", action="store_true", help="print the stats only (e.g. over ssh)")
    p.add_argument("--detect", action="store_true", help="run the detector (configs/perception/detector.yaml)")
    p.add_argument("--detector", default=None, help="detector config (default: configs/perception/detector.yaml)")

    p = add("calibrate", None, "Calibrate the camera (intrinsics: no robot needed)")
    what = p.add_subparsers(dest="what", required=True, metavar="what")
    q = what.add_parser("intrinsics", help="camera matrix and distortion from the ChArUco board")
    q.set_defaults(func=cmd_calibrate_intrinsics, offline=True)
    q.add_argument("--views", type=int, default=20, help="distinct board views to collect")
    q.add_argument("--interval", type=float, default=0.5, help="at most one view per this many seconds")
    q.add_argument("--source", choices=["usb", "ros"], default=None, help="frame source (default: the config's)")
    q.add_argument("--config", default=None, help="camera config (default: configs/perception/camera.yaml)")
    q.add_argument("--detector", default=None, help="detector config (default: configs/perception/detector.yaml)")
    q.add_argument("--print-board", metavar="PNG", default=None, help="write the board image and exit")
    q.add_argument("--timeout", type=float, default=5.0, help="wait this long for the first frame [s]")
    q.add_argument("--no-window", action="store_true", help="no preview window")
    q.add_argument("--free-k3", action="store_true", help="also fit k3 (wide-angle lenses; over-fits otherwise)")
    q.add_argument("-y", "--yes", action="store_true", help="save without asking")
    q = what.add_parser("extrinsics", help="fixed camera's pose in the robot base frame (board on the hand; robot needed)")
    q.set_defaults(func=cmd_calibrate_extrinsics)
    q.add_argument("--poses", type=int, default=15, help="hand poses to collect (at least 10)")
    q.add_argument("--source", choices=["usb", "ros"], default=None, help="frame source (default: the config's)")
    q.add_argument("--config", default=None, help="camera config (default: configs/perception/camera.yaml)")
    q.add_argument("--detector", default=None, help="detector config (default: configs/perception/detector.yaml)")
    q.add_argument("--calibration", default=None, help="calibration file (default: configs/perception/calibration.yaml)")
    q.add_argument("--timeout", type=float, default=5.0, help="wait this long for the first frame [s]")
    q.add_argument("-y", "--yes", action="store_true", help="save without asking")
    return parser


def main(argv: list[str] | None = None, connect_fn: Callable[[str], object] = connect) -> int:
    args = build_parser().parse_args(argv)
    if args.command in OFFLINE or getattr(args, "offline", False):
        return args.func(args)
    robot = connect_fn(args.namespace)
    try:
        return args.func(args, robot)
    except (ValueError, RuntimeError) as e:
        print(f"fr3 {args.command}: {e}", file=sys.stderr)
        return 1
    finally:
        robot.shutdown()


if __name__ == "__main__":
    sys.exit(main())
