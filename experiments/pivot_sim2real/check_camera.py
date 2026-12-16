"""Stage 0b, camera check: the block tracker on a static block — rate, latency, dropouts, noise.

    pixi run -e humble python experiments/pivot_sim2real/check_camera.py --seconds 20
    pixi run -e humble python experiments/pivot_sim2real/check_camera.py --label wedge30   # tilt check on a wedge

No robot needed. Every processed frame is kept; the summary gives the numbers the sim needs for
its camera model (rate, capture → result latency, dropout fraction, position and tilt noise of a
static block) and the mean pose, to compare with the touch-off (position) or a known wedge
(tilt). Writes camera_check_<label>_<stamp>.{json,npz} in $FRANKA_DATA_DIR/pivot_sim2real/.

Before: the block with its tags at its place; configs/perception/extrinsics.yaml calibrated
(calibrate_camera.py), or --allow-uncalibrated for noise/latency only.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from arm_client.paths import data_dir
from arm_client.perception import CameraConfig, make_block_camera

# --- Parameters ---------------------------------------------------------------------------------
SECONDS = 20.0

HERE = Path(__file__).resolve().parent
DATA_DIR = data_dir(HERE.name, fallback=HERE / "data")  # $FRANKA_DATA_DIR/<this folder>; unset: ./data (ignored by git)


def summarize(rows: list[dict], seconds: float) -> dict:
    stamps = np.array([r["stamp"] for r in rows])
    visible = np.array([r["visible"] for r in rows], dtype=bool)
    latency = np.array([r["latency"] for r in rows])
    seen = [r for r in rows if r["visible"]]
    out = {
        "frames": len(rows),
        "rate_hz": (len(rows) - 1) / (stamps[-1] - stamps[0]) if len(rows) > 1 else float("nan"),
        "visible_fraction": float(visible.mean()) if rows else 0.0,
        "longest_dropout_frames": int(max((len(s) for s in "".join("0" if v else "1" for v in visible).split("0")), default=0)),
        "latency_ms": {"mean": 1e3 * float(np.nanmean(latency)), "std": 1e3 * float(np.nanstd(latency)),
                       "p95": 1e3 * float(np.nanpercentile(latency, 95))} if np.isfinite(latency).any() else None,
        "detect_ms_mean": 1e3 * float(np.mean([r["detect_time"] for r in rows])),
        "seconds": seconds,
    }
    if seen:
        pos = np.array([r["block_pos"] for r in seen])
        tilt = np.array([r["tilt"] for r in seen])
        edge = np.array([r["edge_y"] for r in seen])
        out.update({
            "block_pos_mean_m": pos.mean(axis=0).round(5).tolist(),
            "block_pos_std_mm": (1e3 * pos.std(axis=0)).round(3).tolist(),
            "tilt_mean_deg": round(float(np.degrees(tilt.mean())), 3),
            "tilt_std_deg": round(float(np.degrees(tilt.std())), 4),
            "edge_y_mean_m": round(float(edge.mean()), 5),
            "edge_y_std_mm": round(float(1e3 * edge.std()), 3),
            "error_px_mean": round(float(np.mean([r["error"] for r in seen])), 3),
            "tags_used_mean": round(float(np.mean([r["n_tags"] for r in seen])), 2),
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seconds", type=float, default=SECONDS)
    parser.add_argument("--label", default="static")
    parser.add_argument("--source", choices=["usb", "ros"], default=None, help="camera source (default: config)")
    parser.add_argument("--allow-uncalibrated", action="store_true", help="extrinsics not calibrated: noise/latency only")
    args = parser.parse_args()

    rows: list[dict] = []

    def keep(sample) -> None:
        e = sample.result
        rows.append({
            "stamp": sample.frame.stamp, "latency": sample.latency, "detect_time": sample.detect_time,
            "visible": bool(e.visible), "block_pos": e.position, "tilt": e.tilt, "edge_y": e.edge_y,
            "error": e.error, "n_tags": len(e.tag_ids),
        })

    camera = make_block_camera(CameraConfig.from_yaml(source=args.source), allow_uncalibrated=args.allow_uncalibrated, on_sample=keep)
    try:
        camera.wait_until_ready()
        rows.clear()
        print(f"recording {args.seconds:.0f} s ...")
        time.sleep(args.seconds)
        stats = camera.stats()
    finally:
        camera.stop()

    summary = {"label": args.label, "camera": stats.summary(), **summarize(rows, args.seconds)}
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    base = DATA_DIR / f"camera_check_{args.label}_{stamp}"
    base.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    np.savez(base.with_suffix(".npz"), **{k: np.array([r[k] for r in rows]) for k in rows[0]} if rows else {})
    print(json.dumps(summary, indent=2))
    print(f"written: {base}.json/.npz")


if __name__ == "__main__":
    main()
