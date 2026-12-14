"""arm_client.perception.calibration without a camera: ChArUco board, intrinsics, hand-eye."""

import cv2
import numpy as np
import pytest
from arm_client.perception import Frame, Intrinsics
from arm_client.perception.calibration import BoardView, CameraCalibration, CharucoStage, IntrinsicCalibration

W, H = 640, 480
INTR = Intrinsics.from_pinhole(606.1, 606.1, 309.7, 245.0, W, H)
BOARD = dict(squares=(7, 5), square_size=0.035, marker_size=0.0245)   # the printed charuco_7x5_A4.pdf
rng = np.random.default_rng(0)


def pose(t, rpy):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rpy, float))[0] if np.ndim(rpy) == 1 and len(rpy) == 3 else rpy
    T[:3, 3] = t
    return T


def euler(rx, ry, rz):
    Rx = cv2.Rodrigues(np.array([rx, 0.0, 0.0]))[0]
    Ry = cv2.Rodrigues(np.array([0.0, ry, 0.0]))[0]
    Rz = cv2.Rodrigues(np.array([0.0, 0.0, rz]))[0]
    return Rz @ Ry @ Rx


def project(points, T, K, dist=None):
    rvec = cv2.Rodrigues(T[:3, :3])[0]
    return cv2.projectPoints(np.asarray(points, float).reshape(-1, 3), rvec, T[:3, 3], K, dist)[0].reshape(-1, 2)


def board_pose_in_view(z):
    """Board centre in front of the camera at depth z, tilted 10-40 deg (board z points away from the camera)."""
    size = np.array([7 * 0.035, 5 * 0.035, 0.0])
    tilt = np.deg2rad(rng.uniform(10, 40)) * rng.choice([-1, 1], 2)
    R = euler(tilt[0], tilt[1], rng.uniform(-0.3, 0.3))
    centre = np.array([rng.uniform(-0.06, 0.06), rng.uniform(-0.04, 0.04), z])
    return pose(centre - R @ (size / 2), R)


def render_board(stage, T_cam_board, K):
    """Board image (from the stage's board) warped into a 640x480 grey frame, 4x supersampled."""
    S, px = 4, 160
    img = stage.board_image(px_per_square=px)
    img = cv2.copyMakeBorder(img, px // 2, px // 2, px // 2, px // 2, cv2.BORDER_CONSTANT, value=255)
    h, w = img.shape
    m = 0.035 / px                                                     # metres per board-image pixel
    src = np.float32([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])
    b = px // 2                                                        # pixel edges -0.5 .. w-0.5 span x = -b*m .. (w-b)*m
    obj = np.array([[-b * m, -b * m, 0], [(w - b) * m, -b * m, 0], [(w - b) * m, (h - b) * m, 0], [-b * m, (h - b) * m, 0]])
    KH = K.copy(); KH[:2] *= S; KH[0, 2] = (K[0, 2] + 0.5) * S - 0.5; KH[1, 2] = (K[1, 2] + 0.5) * S - 0.5
    dst = project(obj, T_cam_board, KH).astype(np.float32)
    big = np.full((H * S, W * S), 140, np.uint8)
    big = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (W * S, H * S), dst=big,
                              borderMode=cv2.BORDER_TRANSPARENT)
    small = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA).astype(float)
    return np.clip(small + rng.normal(0, 2, small.shape), 0, 255).astype(np.uint8)


def frame(img):
    return Frame(img, INTR, stamp=0.0, received=0.0)


def synthetic_view(stage, T, K, dist):
    obj = stage.board.getChessboardCorners()
    ids = np.arange(len(obj))
    corners = project(obj, T, K, dist)
    inside = (corners[:, 0] > 5) & (corners[:, 0] < W - 5) & (corners[:, 1] > 5) & (corners[:, 1] < H - 5)
    return BoardView(corners=corners[inside], ids=ids[inside], object_points=obj[inside], image_size=(W, H), T_cam_board=None)


def test_charuco_stage_finds_board_corners_and_pose():
    stage = CharucoStage(**BOARD)
    T = pose((-0.12, -0.08, 0.45), euler(0.3, -0.2, 0.1))
    view = stage(frame(render_board(stage, T, INTR.K)), None)
    assert view is not None and len(view.ids) >= 20
    truth = project(stage.board.getChessboardCorners()[view.ids], T, INTR.K)
    assert np.abs(view.corners - truth).max() < 0.3
    np.testing.assert_allclose(view.T_cam_board[:3, 3], T[:3, 3], atol=2e-3)


def test_charuco_stage_returns_none_without_board():
    assert CharucoStage(**BOARD)(frame(np.full((H, W), 140, np.uint8)), None) is None


def test_charuco_stage_rejects_bad_sizes():
    with pytest.raises(ValueError):
        CharucoStage(squares=(7, 5), square_size=None, marker_size=0.02)
    with pytest.raises(ValueError):
        CharucoStage(squares=(7, 5), square_size=0.02, marker_size=0.03)


def test_intrinsics_recovered_from_synthetic_views():
    stage = CharucoStage(**BOARD)
    K = INTR.K
    dist = np.array([0.08, -0.12, 0.0, 0.0, 0.0])
    calib = IntrinsicCalibration()
    while calib.n_views < 20:
        calib.add(synthetic_view(stage, board_pose_in_view(rng.uniform(0.35, 0.7)), K, dist))
    result = calib.solve()
    assert (result.width, result.height) == (W, H)
    assert abs(result.K[0, 0] / K[0, 0] - 1) < 0.005
    assert abs(result.dist[0] - 0.08) < 0.01
    assert result.rms < 0.1


def test_intrinsics_need_enough_distinct_views():
    stage = CharucoStage(**BOARD)
    view = synthetic_view(stage, board_pose_in_view(0.5), INTR.K, None)
    calib = IntrinsicCalibration()
    kept = [calib.add(view) for _ in range(20)]
    assert kept[0] and not any(kept[1:]) and calib.n_views == 1
    with pytest.raises(ValueError, match="1 of 15"):
        calib.solve()


def test_calibration_yaml_round_trip(tmp_path):
    calib = CameraCalibration(width=W, height=H, K=INTR.K, dist=np.array([0.1, -0.05, 0, 0, 0.0]), rms=0.21,
                              T_base_cam=pose((0.5, 0.1, 0.4), euler(1.0, 0.0, 0.5)),
                              hand_eye_residual={"position_mm": 1.2, "rotation_deg": 0.3}, serial="327122077310")
    path = tmp_path / "calibration.yaml"
    calib.save(path)
    back = CameraCalibration.load(path)
    assert back.has_intrinsics and back.has_extrinsics and back.serial == "327122077310" and back.date
    np.testing.assert_allclose(back.K, calib.K)
    np.testing.assert_allclose(back.T_base_cam, calib.T_base_cam)
    empty = tmp_path / "empty.yaml"
    empty.write_text("width: null\nheight: null\nK: null\ndist: null\nrms: null\nT_base_cam: null\n")
    assert not CameraCalibration.load(empty).has_intrinsics and not CameraCalibration.load(empty).has_extrinsics


# -- hand-eye (eye-to-hand: camera fixed, board on the hand) ------------------------------------------


def _hand_eye_data(n, rotate_axes="xyz", noise=(0.0005, np.deg2rad(0.2)), seed=7):
    rng = np.random.default_rng(seed)  # own generator: the result does not depend on test order

    T_base_cam = pose((0.9, -0.3, 0.5), euler(-1.9, 0.1, 1.4))
    T_ee_board = pose((0.01, -0.02, 0.06), euler(0.1, -0.2, 0.3))
    hand = []
    for _ in range(n):
        a = np.deg2rad(rng.uniform(-30, 30, 3)) * np.array([c in rotate_axes for c in "xyz"])
        T_base_ee = pose((0.5 + rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), 0.4 + rng.uniform(-0.15, 0.15)),
                         euler(np.pi + a[0], a[1], a[2]))
        T_cam_board = np.linalg.inv(T_base_cam) @ T_base_ee @ T_ee_board
        T_cam_board[:3, 3] += rng.normal(0, noise[0], 3)
        T_cam_board[:3, :3] = cv2.Rodrigues(rng.normal(0, noise[1], 3))[0] @ T_cam_board[:3, :3]
        hand.append((T_base_ee, T_cam_board))
    return T_base_cam, hand


def test_hand_eye_recovers_camera_pose():
    from arm_client.perception.calibration import HandEyeCalibration

    truth, data = _hand_eye_data(20)
    he = HandEyeCalibration()
    for T_base_ee, T_cam_board in data:
        he.add(T_base_ee, T_cam_board)
    T, residual = he.solve()
    # board-pose noise 0.5 mm / 0.2 deg: all OpenCV solvers give ~1.6 mm median, 2.7 mm p90 (20 seeds)
    assert np.linalg.norm(T[:3, 3] - truth[:3, 3]) < 3e-3
    angle = np.linalg.norm(cv2.Rodrigues(T[:3, :3].T @ truth[:3, :3])[0])
    assert np.rad2deg(angle) < 0.5
    assert residual["position_mm"] < 3.0 and residual["rotation_deg"] < 1.0


def test_hand_eye_rejects_degenerate_motion():
    from arm_client.perception.calibration import HandEyeCalibration

    _, data = _hand_eye_data(15, rotate_axes="z")
    he = HandEyeCalibration()
    for T_base_ee, T_cam_board in data:
        he.add(T_base_ee, T_cam_board)
    with pytest.raises(ValueError, match="rotation"):
        he.solve()


def test_hand_eye_needs_enough_poses():
    from arm_client.perception.calibration import HandEyeCalibration

    _, data = _hand_eye_data(5)
    he = HandEyeCalibration()
    for T_base_ee, T_cam_board in data:
        he.add(T_base_ee, T_cam_board)
    with pytest.raises(ValueError, match="5 of 10"):
        he.solve()


def test_intrinsics_with_k3_fixed_by_default():
    stage = CharucoStage(**BOARD)
    calib = IntrinsicCalibration()
    gen = np.random.default_rng(3)
    while calib.n_views < 20:
        T = board_pose_in_view(gen.uniform(0.35, 0.7))
        calib.add(synthetic_view(stage, T, INTR.K, np.array([0.08, -0.12, 0.0, 0.0, 0.0])))
    assert calib.solve().dist[4] == 0.0                      # k3 held at 0 unless asked
    assert calib.solve(fix_k3=False).dist[4] != 0.0
