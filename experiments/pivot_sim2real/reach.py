"""Stage 1, go-to-pose: the fingertip follows contact_lab's reach programme on osc_controller.

    pixi run -e humble python experiments/pivot_sim2real/reach.py            # asks before moving
    pixi run -e humble python experiments/pivot_sim2real/reach.py --dry-run  # shadow: nothing moves
    ... --camera     # also log the block from the camera (obs stream + every frame on `camera`)

Steps of 1 cm then smooth 10 cm moves along x, y, z from Q_READY, targets at 100 Hz, fingertip
orientation held. One run per repetition in $FRANKA_DATA_DIR/pivot_sim2real/ (never overwritten);
compare each with the simulation in adl-python (isaaclab env):

    python projects/nonprehensile/scripts/reach_test.py --compare sim <run dir>

Before: the server runs osc_controller with the preset in OSC_PRESET (gains as in the sim:
Kp 600 1/s², inertia decoupling), hw_type:=real (franka_robot_state_broadcaster), and
TIP_IN_FLANGE is the measured fingertip. No fingertip on the hand yet? The programme still runs:
the "fingertip" is then a point TIP_IN_FLANGE from the flange, in free space.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from analyze import summarize
from arm_client.paths import data_dir
from arm_client.robot import Robot
from fr3_gym import FR3Env, SafetyLimits
from fr3_gym.state import DEFAULT_TIP_IN_FLANGE
from fr3_gym.tasks import ReachConfig, ReachTask

# --- Parameters ---------------------------------------------------------------------------------
NAME = "reach"
REPETITIONS = 3
CONFIG = ReachConfig()  # contact_lab's defaults: 100 Hz, steps 1 cm, moves 10 cm in 1.5 s, dwell 1 s
TIP_IN_FLANGE = DEFAULT_TIP_IN_FLANGE  # (m) fingertip centre in the flange frame: measure it
# None: the controller tracks the Desk end effector (read from F_T_EE) and the env converts the
# fingertip target; TIP_IN_FLANGE once osc_controller has the ee_offset parameter set to the tip.
CONTROLLER_POINT_IN_FLANGE = None
CONTROLLER = "osc_controller"
OSC_PRESET = "configs/controllers/osc/pivot.yaml"  # recorded in the metadata; load it on the server
LIMITS = SafetyLimits(max_force=15.0)  # free space: any contact is unexpected
NOTES = "stage 1 go-to-pose (contact_lab reach programme)"

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA_DIR = data_dir(HERE.name, fallback=HERE / "data")  # $FRANKA_DATA_DIR/<this folder>; unset: ./data (ignored by git)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="shadow mode: read and log, command nothing")
    parser.add_argument("-y", "--yes", action="store_true", help="do not ask before moving")
    parser.add_argument("-n", "--repetitions", type=int, default=REPETITIONS)
    parser.add_argument(
        "--camera", action="store_true", help="log the block (configs/perception/*.yaml, calibrated extrinsics)"
    )
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session = {"name": NAME, "started": stamp, "notes": NOTES, "runs": []}
    session_file = DATA_DIR / f"session_{NAME}_{stamp}.json"
    params = {
        "task": "reach",
        "reach_config": CONFIG.__dict__,
        "tip_in_flange": list(TIP_IN_FLANGE),
        "controller_point_in_flange": None if CONTROLLER_POINT_IN_FLANGE is None else list(CONTROLLER_POINT_IN_FLANGE),
        "controller": CONTROLLER,
        "osc_preset": OSC_PRESET,
        "limits": LIMITS.__dict__,
        "dry_run": args.dry_run,
        "camera": args.camera,
    }

    robot = Robot(namespace="fr3")
    robot.wait_until_ready()
    camera = None
    if args.camera:
        from arm_client.perception import make_block_camera

        camera = make_block_camera()
        camera.wait_until_ready()
    if not args.dry_run and not args.yes:
        input(
            f"{args.repetitions} x reach programme ({ReachTask(CONFIG).episode_time:.1f} s each) on {CONTROLLER} "
            f"({OSC_PRESET}), starting with a joint move to Q_READY. Enter to start, Ctrl-C to cancel. "
        )
    try:
        if not args.dry_run:
            robot.osc_controller_parameters_client.load_param_config(REPO / OSC_PRESET)
        for rep in range(args.repetitions):
            run_name = f"{NAME}_{rep}_{stamp}"
            with robot.record(
                run_name, output_dir=DATA_DIR, notes=NOTES, metadata={**params, "repetition": rep}, robot_state=True
            ) as run:
                if camera is not None:
                    from arm_client.perception.camera import sample_logger

                    camera.on_sample = sample_logger(run)  # every frame, at the camera rate
                env = FR3Env(
                    robot,
                    ReachTask(CONFIG),
                    controller=CONTROLLER,
                    tip_in_flange=TIP_IN_FLANGE,
                    controller_point_in_flange=CONTROLLER_POINT_IN_FLANGE,
                    limits=LIMITS,
                    recording=run,
                    dry_run=args.dry_run,
                    camera=camera,
                )
                try:
                    env.wait_for_state()
                    env.reset()
                    while True:
                        *_, terminated, truncated, info = env.step(env.action_space.sample())
                        if terminated or truncated:
                            break
                finally:
                    env.close()
                    if camera is not None:
                        camera.on_sample = None
            session["runs"].append(run.run_dir.name)
            print(f"[{rep}] {run.summary()} -> {run.run_dir}")
            print(f"[{rep}] {summarize(run.run_dir)}")
            if info["abort"]:
                print(f"[{rep}] aborted: {info['abort']}; stopping")
                break
    finally:
        if session["runs"]:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            session_file.write_text(json.dumps(session, indent=2))
            print(f"Session: {session_file}")
        if camera is not None:
            camera.stop()
        robot.shutdown()


if __name__ == "__main__":
    main()
