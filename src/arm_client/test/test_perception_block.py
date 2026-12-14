"""Tags, block tracking and calibration on synthetic images (no camera)."""

import dataclasses
import threading
import time

import numpy as np
import pytest
from arm_client.perception import (
    BlockTracker,
    BlockTrackerConfig,
    CameraExtrinsics,
    Frame,
    FrameSource,
    Intrinsics,
    TagDetector,
    TagMount,
    make_block_camera,
    tag_dictionary,
)
from arm_client.perception.block import FACE_AXES, BlockGeometry, tilt_and_edge
from arm_client.perception.calibration import CalibrationSample, calibrate_eye_to_hand, calibration_poses
from arm_client.perception.camera import Camera, sample_logger
from arm_client.perception.config import CameraConfig
from arm_client.perception.geometry import invert, look_at, make_T, quat_xyzw
from arm_client.perception.synthetic import PlacedTag, block_tags, synthetic_frame
from arm_client.perception.tags import PoseSolution, tag_pose
from scipy.spatial.transform import Rotation

INTR = Intrinsics.from_pinhole(910.0, 910.0, 640.0, 360.0, 1280, 720)  # D435-like color, 1280x720
T_BASE_CAM = look_at([1.10, 0.0, 0.45], [0.45, 0.0, 0.40])  # beyond the block, looking back along -x
CONFIG = BlockTrackerConfig(
    tags=[TagMount(0, (0.05, -0.05, 0.0), "+x"), TagMount(1, (0.05, 0.05, 0.0), "+x")]
)
W, H = CONFIG.block.width, CONFIG.block.height


def pivoted(tilt: float, slip: float = 0.0) -> np.ndarray:
    """Block pose after pivoting by `tilt` about its bottom +y edge (at y = 0.10 + slip, table z 0.30)."""
    edge = np.array([0.45, 0.10 + slip, 0.30])
    R = Rotation.from_euler("x", -tilt).as_matrix()  # top toward +y
    return make_T(R, edge + R @ np.array([0.0, -W / 2, H / 2]))


def frame_of(T_base_block, config=CONFIG, seed=0, **kw):
    kw.setdefault("noise", 2.0)
    return synthetic_frame(INTR, T_BASE_CAM, block_tags(config, T_base_block), rng=np.random.default_rng(seed), **kw)


# -- tags ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["tag36h11", "TAG25H9", "apriltag_tag16h5", "aruco_4x4_50", "DICT_5X5_100", "aruco_original"])
def test_tag_family_names(name):
    assert tag_dictionary(name) is not None


def test_unknown_tag_family():
    with pytest.raises(ValueError, match="unknown tag family"):
        tag_dictionary("qr_code")


def test_detector_finds_only_its_family_and_ids():
    T_tag = make_T(np.column_stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]]), [0.5, 0.0, 0.40])  # facing the camera
    for family in ["tag36h11", "tag25h9", "aruco_4x4_50"]:
        frame = synthetic_frame(INTR, T_BASE_CAM, [PlacedTag(family, 3, 0.04, T_tag)])
        assert [d.id for d in TagDetector(family).detect(frame)] == [3]
        assert TagDetector(family, ids=[4]).detect(frame) == []
    frame = synthetic_frame(INTR, T_BASE_CAM, [PlacedTag("tag25h9", 3, 0.04, T_tag)])
    assert TagDetector("tag36h11").detect(frame) == []


def test_single_tag_pose():
    T_tag = make_T(Rotation.from_euler("y", 20, degrees=True).as_matrix() @ np.column_stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]]), [0.5, 0.02, 0.38])
    frame = synthetic_frame(INTR, T_BASE_CAM, [PlacedTag("tag36h11", 7, 0.04, T_tag)])
    (det,) = TagDetector().detect(frame)
    best = tag_pose(det, 0.04, INTR)[0]
    T_est = T_BASE_CAM @ best.T
    error = T_est[:3, 3] - T_tag[:3, 3]
    # one small tag: depth (along the optical axis, ~ base x here) is the weak direction
    assert np.linalg.norm(error[1:]) < 1.5e-3 and abs(error[0]) < 6e-3
    assert Rotation.from_matrix(T_est[:3, :3].T @ T_tag[:3, :3]).magnitude() < np.deg2rad(1.0)
    assert best.error < 0.5


# -- block geometry and config ------------------------------------------------------------------


def test_face_axes_are_right_handed_and_outward():
    for face, (x, y, z) in FACE_AXES.items():
        np.testing.assert_array_equal(np.cross(x, y), z)
        assert np.dot(z, np.eye(3)["xyz".index(face[1])]) == (1 if face[0] == "+" else -1)


def test_tag_mount_frame():
    T = TagMount(0, (0.05, -0.05, 0.0), "+x").T_block_tag
    np.testing.assert_allclose(T[:3, :3], np.column_stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]]))
    T90 = TagMount(0, (0.05, 0.0, 0.0), "+x", rotation_deg=90).T_block_tag
    np.testing.assert_allclose(T90[:3, 0], [0, 0, 1], atol=1e-12)  # printed turned: its x now up


def test_config_validation_and_repo_file():
    with pytest.raises(ValueError, match="not on the \\+x face"):
        BlockTrackerConfig(tags=[TagMount(0, (0.04, 0.0, 0.0), "+x")])
    with pytest.raises(ValueError, match="duplicate"):
        BlockTrackerConfig(tags=[TagMount(0, (0.05, 0.0, 0.0)), TagMount(0, (0.05, 0.05, 0.0))])
    with pytest.raises(ValueError, match="unknown block config"):
        BlockTrackerConfig.from_dict({"tag_famly": "tag36h11"})
    repo = BlockTrackerConfig.from_yaml()
    assert repo.tag_family and repo.tags and repo.block == BlockGeometry(0.20, 0.10, 0.05)


def test_tilt_and_edge_match_contact_lab_formula():
    """Parity with contact_lab.tasks.pivot.task.tilt_and_slip (its quaternion form, copied)."""

    def contact_lab(pos, quat, width, height):
        qx, qy, qz, qw = quat
        zy = 2.0 * (qy * qz - qw * qx)
        zz = 1.0 - 2.0 * (qx * qx + qy * qy)
        yy = 1.0 - 2.0 * (qx * qx + qz * qz)
        return np.arctan2(zy, zz), pos[1] + yy * 0.5 * width - zy * 0.5 * height

    rng = np.random.default_rng(0)
    for _ in range(20):
        R = Rotation.from_rotvec(rng.normal(scale=0.6, size=3)).as_matrix()
        pos = rng.normal(size=3)
        tilt, edge = tilt_and_edge(R, pos, CONFIG.block)
        expected = contact_lab(pos, quat_xyzw(R), W, H)
        assert tilt == pytest.approx(expected[0]) and edge == pytest.approx(expected[1])
    # the pivoted poses of these tests: tilt as built, the edge stays put
    for tilt in (0.0, 0.5, np.pi / 2):
        T = pivoted(tilt, slip=0.004)
        t, e = tilt_and_edge(T[:3, :3], T[:3, 3], CONFIG.block)
        assert t == pytest.approx(tilt) and e == pytest.approx(0.104)


# -- tracking -----------------------------------------------------------------------------------


@pytest.mark.parametrize("tilt_deg", [0, 15, 45, 75, 90])
def test_tracker_through_the_pivot(tilt_deg):
    tracker = BlockTracker(CONFIG, T_BASE_CAM)
    T = pivoted(np.deg2rad(tilt_deg), slip=0.003)
    est = tracker(frame_of(T, seed=tilt_deg))
    assert est.visible and est.tag_ids == (0, 1)
    assert np.linalg.norm(est.position - T[:3, 3]) < 4e-3
    assert abs(est.tilt - np.deg2rad(tilt_deg)) < np.deg2rad(0.5)
    assert est.edge_y == pytest.approx(0.103, abs=4e-3)
    assert est.quat[3] >= 0 and est.error < 1.0
    np.testing.assert_allclose(est.T_base_block, T_BASE_CAM @ est.T_cam_block)


def test_tracker_with_one_tag_and_without_tags():
    tracker = BlockTracker(CONFIG, T_BASE_CAM)
    one = dataclasses.replace(CONFIG, tags=[CONFIG.tags[1]])
    est = tracker(frame_of(pivoted(0.3), config=one))  # only tag 1 printed
    assert est.visible and est.tag_ids == (1,)
    assert abs(est.tilt - 0.3) < np.deg2rad(2.0)
    empty = Frame(np.full((720, 1280, 3), 110, np.uint8), INTR, stamp=0.0, received=time.monotonic())
    est = tracker(empty)
    assert not est.visible and "no block tag" in est.reason and np.isnan(est.tilt)


def test_foreign_tags_are_ignored():
    tracker = BlockTracker(CONFIG, T_BASE_CAM)
    T_other = make_T(np.column_stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]]), [0.5, -0.2, 0.40])
    frame = synthetic_frame(INTR, T_BASE_CAM, [PlacedTag("tag36h11", 9, 0.03, T_other)])
    est = tracker(frame)
    assert not est.visible and [d.id for d in est.detections] == [9]


def test_ambiguous_solutions_resolved_by_prior():
    tracker = BlockTracker(CONFIG, np.eye(4))
    flat = make_T(np.eye(3), [0, 0, 1])
    flipped = make_T(Rotation.from_euler("x", 40, degrees=True).as_matrix(), [0, 0, 1])
    sols = [PoseSolution(flipped, 0.30, 0.9), PoseSolution(flat, 0.33, 0.9)]
    assert tracker._choose(sols, now=0.0) is sols[1]  # no prior: nearest to lying flat
    tracker._prior, tracker._prior_time = flipped[:3, :3], 0.0
    assert tracker._choose(sols, now=0.5) is sols[0]  # recent prior
    assert tracker._choose(sols, now=5.0) is sols[1]  # prior too old
    clear = [PoseSolution(flipped, 0.1, 0.2), PoseSolution(flat, 0.5, 0.2)]
    tracker.reset_prior()
    assert tracker._choose(clear, now=0.0) is clear[0]  # not ambiguous: best fit


# -- calibration and extrinsics -----------------------------------------------------------------


def test_eye_to_hand_calibration_recovers_the_camera():
    R_ee = Rotation.from_euler("x", 180, degrees=True).as_matrix()  # hand pointing down
    center = np.array([0.50, 0.0, 0.40])
    T_base_tag = make_T(np.column_stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]]), center + [0.02, 0.0, -0.06])
    T_ee_tag = invert(make_T(R_ee, center)) @ T_base_tag
    detector, rng, samples = TagDetector("tag36h11", ids=[10]), np.random.default_rng(3), []
    for T_ee in calibration_poses(center, R_ee, n=14):
        frame = synthetic_frame(INTR, T_BASE_CAM, [PlacedTag("tag36h11", 10, 0.04, T_ee @ T_ee_tag)], noise=2.0, rng=rng)
        found = detector.detect(frame)
        if found:
            samples.append(CalibrationSample(T_ee, found[0].corners))
    assert len(samples) >= 12
    result = calibrate_eye_to_hand(samples, INTR, 0.04)
    assert np.linalg.norm(result.T_base_cam[:3, 3] - T_BASE_CAM[:3, 3]) < 1.5e-3
    assert Rotation.from_matrix(result.T_base_cam[:3, :3].T @ T_BASE_CAM[:3, :3]).magnitude() < np.deg2rad(0.1)
    assert np.linalg.norm(result.T_ee_tag[:3, 3] - T_ee_tag[:3, 3]) < 1.5e-3
    assert result.rms_px < 0.6 and "camera at" in result.summary()
    with pytest.raises(ValueError, match="at least 4"):
        calibrate_eye_to_hand(samples[:3], INTR, 0.04)


def test_extrinsics_round_trip_and_repo_guess(tmp_path):
    ext = CameraExtrinsics(T_BASE_CAM, calibrated=True, info={"rms_px": np.float64(0.3), "n": np.int64(12)})
    loaded = CameraExtrinsics.from_yaml(ext.to_yaml(tmp_path / "e.yaml", header="# test\n"))
    np.testing.assert_allclose(loaded.T_base_cam, T_BASE_CAM, atol=1e-6)
    assert loaded.calibrated and loaded.info["rms_px"] == 0.3 and "written" in loaded.info
    repo = CameraExtrinsics.from_yaml()
    assert repo.T_base_cam.shape == (4, 4)


def test_make_block_camera_refuses_uncalibrated_extrinsics():
    guess = CameraExtrinsics(T_BASE_CAM, calibrated=False)
    with pytest.raises(RuntimeError, match="not calibrated"):
        make_block_camera(CameraConfig(), extrinsics=guess, start=False)
    camera = make_block_camera(CameraConfig(), extrinsics=guess, allow_uncalibrated=True, start=False)
    assert isinstance(camera.detector, BlockTracker)


class ReplaySource(FrameSource):
    """Hands out prepared frames, one per read."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.n = 0

    def start(self):
        pass

    def stop(self):
        pass

    @property
    def received(self):
        return self.n

    def read(self, timeout=1.0):
        if self.n >= len(self.frames):
            time.sleep(min(timeout or 0.01, 0.01))
            return None
        f = self.frames[self.n]
        self.n += 1
        return dataclasses.replace(f, received=time.monotonic(), seq=self.n)


def test_camera_runs_the_tracker_and_logs_every_frame():
    frames = [frame_of(pivoted(np.deg2rad(t)), seed=i) for i, t in enumerate([0, 10, 20])]

    class Log:
        def __init__(self):
            self.rows, self.lock = [], threading.Lock()

        def log(self, stream, values):
            with self.lock:
                self.rows.append((stream, values))

    log = Log()
    camera = Camera(ReplaySource(frames), detector=BlockTracker(CONFIG, T_BASE_CAM), on_sample=sample_logger(log))
    with camera:
        deadline = time.monotonic() + 5.0
        while camera.stats().processed < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
    last = camera.latest().result
    assert last.visible and abs(last.tilt - np.deg2rad(20)) < np.deg2rad(0.5)
    assert len(log.rows) == 3 and all(s == "camera" for s, _ in log.rows)
    assert {"stamp", "latency", "visible", "block_pos", "tilt", "edge_y"} <= set(log.rows[-1][1])
