"""arm_client.perception.markers without a camera: AprilTag stage and marker poses on rendered tags."""

import cv2
import numpy as np
import pytest
from arm_client.perception import Frame, Intrinsics
from arm_client.perception.markers import AprilTagStage, marker_object_points

W, H = 640, 480
INTR = Intrinsics.from_pinhole(606.1, 606.1, 309.7, 245.0, W, H)   # the D435 at 640x480 (factory)
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def euler(rx, ry, rz):
    R = [cv2.Rodrigues(np.array(v, float))[0] for v in ([rx, 0, 0], [0, ry, 0], [0, 0, rz])]
    return R[2] @ R[1] @ R[0]


def pose(t, rpy):
    """4x4 pose; rpy=(pi, 0, 0) is a tag facing the camera (near identity it shows its back)."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = euler(*rpy), t
    return T


def project(points, T, intr, dist=None):
    rvec = cv2.Rodrigues(T[:3, :3])[0]
    return cv2.projectPoints(np.asarray(points, float), rvec, T[:3, 3], intr.K, dist)[0].reshape(-1, 2)


def render_tag(marker_id, size, T_cam_tag, intr, image=None, seed=0):
    """A 36h11 tag (100 px white quiet zone) rendered 4x supersampled into a grey frame; returns the
    image and the true corners (TL, TR, BR, BL; OpenCV pixel centres)."""
    S, side, pad = 4, 400, 100
    tag = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(DICT, marker_id, side), pad, pad, pad, pad,
                             cv2.BORDER_CONSTANT, value=255)
    src = np.float32([[pad - 0.5, pad - 0.5], [pad + side - 0.5, pad - 0.5],
                      [pad + side - 0.5, pad + side - 0.5], [pad - 0.5, pad + side - 0.5]])
    KH = intr.K.copy()
    KH[:2] *= S
    KH[0, 2], KH[1, 2] = (intr.cx + 0.5) * S - 0.5, (intr.cy + 0.5) * S - 0.5
    dst = cv2.projectPoints(marker_object_points(size), cv2.Rodrigues(T_cam_tag[:3, :3])[0], T_cam_tag[:3, 3], KH,
                            None)[0].reshape(4, 2).astype(np.float32)
    big = np.full((H * S, W * S), 140, np.uint8) if image is None else cv2.resize(image, (W * S, H * S))
    big = cv2.warpPerspective(tag, cv2.getPerspectiveTransform(src, dst), (W * S, H * S), dst=big,
                              borderMode=cv2.BORDER_TRANSPARENT)
    small = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA).astype(float)
    noisy = small + np.random.default_rng(seed).normal(0, 2, small.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8), project(marker_object_points(size), T_cam_tag, intr)


def frame(img):
    return Frame(img, INTR, stamp=0.0, received=0.0)


def test_detects_rendered_tag_with_opencv_corner_convention():
    T = pose((0.02, -0.01, 0.40), (np.pi + 0.3, -0.2, 0.1))
    img, corners = render_tag(7, 0.04, T, INTR)
    (m,) = AprilTagStage()(frame(img), None)
    assert m.id == 7
    # measured 0.02 px median; the 0.5 px shift or a wrong corner order would give >= 0.7 px
    np.testing.assert_allclose(m.corners, corners, atol=0.15)


def test_blank_frame_gives_no_markers():
    img = np.clip(140 + np.random.default_rng(1).normal(0, 2, (H, W)), 0, 255).astype(np.uint8)
    assert AprilTagStage()(frame(img), None) == []


def test_marker_cut_by_image_border_is_not_detected():
    img, corners = render_tag(7, 0.04, pose((0.21, 0.0, 0.40), (np.pi, 0, 0)), INTR)
    assert corners[:, 0].max() > W                                     # half of it is outside the image
    assert AprilTagStage()(frame(img), None) == []


def test_color_frame_and_two_tags_sorted_by_id():
    img, _ = render_tag(9, 0.04, pose((-0.08, 0.0, 0.45), (np.pi, 0.1, 0)), INTR)
    img, _ = render_tag(3, 0.04, pose((0.08, 0.0, 0.45), (np.pi, -0.1, 0)), INTR, image=img, seed=1)
    markers = AprilTagStage()(frame(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)), None)
    assert [m.id for m in markers] == [3, 9]


def test_unknown_family_raises():
    with pytest.raises(ValueError):
        AprilTagStage(family="tag99h9")


# -- marker poses ---------------------------------------------------------------------------------


def _angle_deg(Ra, Rb):
    return np.rad2deg(np.linalg.norm(cv2.Rodrigues(Ra.T @ Rb)[0]))


def _exact_marker(marker_id, size, T, intr=INTR, dist=None):
    from arm_client.perception.markers import Marker

    return Marker(id=marker_id, corners=project(marker_object_points(size), T, intr, dist))


def test_pose_of_rendered_tag_matches_truth():
    from arm_client.perception import Pipeline
    from arm_client.perception.markers import MarkerPoseStage

    T = pose((0.02, -0.01, 0.40), (np.pi + 0.5, -0.3, 0.2))
    img, _ = render_tag(5, 0.04, T, INTR)
    (p,) = Pipeline([AprilTagStage(), MarkerPoseStage(marker_size=0.04)])(frame(img))["marker_poses"]
    assert p.id == 5 and p.size == 0.04
    assert np.linalg.norm(p.T_cam_marker[:3, 3] - T[:3, 3]) < 1e-3
    assert _angle_deg(p.T_cam_marker[:3, :3], T[:3, :3]) < 0.5
    assert p.error < 0.3 and p.ambiguity < 0.5


def test_pose_from_exact_corners_is_exact():
    from arm_client.perception.markers import MarkerPoseStage

    T = pose((-0.05, 0.03, 0.5), (np.pi + 0.4, 0.2, -0.3))
    (p,) = MarkerPoseStage(marker_size=0.05)(frame(np.zeros((H, W), np.uint8)), [_exact_marker(2, 0.05, T)])
    np.testing.assert_allclose(p.T_cam_marker, T, atol=1e-6)


def test_pose_uses_per_id_size_and_skips_unknown_size():
    from arm_client.perception.markers import MarkerPoseStage

    T1 = pose((-0.05, 0.0, 0.5), (np.pi + 0.4, 0.0, 0.0))
    T2 = pose((0.05, 0.0, 0.5), (np.pi + 0.4, 0.0, 0.0))
    markers = [_exact_marker(1, 0.06, T1), _exact_marker(2, 0.04, T2)]
    (p,) = MarkerPoseStage(sizes={1: 0.06})(frame(np.zeros((H, W), np.uint8)), markers)
    assert p.id == 1 and p.size == 0.06
    np.testing.assert_allclose(p.T_cam_marker[:3, 3], T1[:3, 3], atol=1e-6)


def test_pose_stage_needs_a_positive_size():
    from arm_client.perception.markers import MarkerPoseStage

    with pytest.raises(ValueError):
        MarkerPoseStage()
    with pytest.raises(ValueError):
        MarkerPoseStage(marker_size=0.0)
    with pytest.raises(ValueError):
        MarkerPoseStage(sizes={3: -0.01})


def test_frontal_marker_reports_ambiguity():
    from arm_client.perception import Pipeline
    from arm_client.perception.markers import MarkerPoseStage

    img, _ = render_tag(4, 0.03, pose((0.0, 0.0, 0.8), (np.pi, 0, 0)), INTR)
    (p,) = Pipeline([AprilTagStage(decimate=1.0), MarkerPoseStage(marker_size=0.03)])(frame(img))["marker_poses"]
    assert p.ambiguity > 0.5                                             # measured 0.82 (tilted 0.4 m tag: 0.00)


def test_pose_stage_uses_matching_calibration():
    from arm_client.perception.calibration import CameraCalibration
    from arm_client.perception.markers import MarkerPoseStage

    dist = np.array([0.1, -0.05, 0.0, 0.0, 0.0])
    T = pose((0.12, 0.08, 0.45), (np.pi + 0.3, 0.2, 0.0))                 # off-centre: distortion matters
    markers = [_exact_marker(0, 0.05, T, dist=dist)]
    calibration = CameraCalibration(width=W, height=H, K=INTR.K.copy(), dist=dist)
    (good,) = MarkerPoseStage(marker_size=0.05, calibration=calibration)(frame(np.zeros((H, W), np.uint8)), markers)
    (bad,) = MarkerPoseStage(marker_size=0.05)(frame(np.zeros((H, W), np.uint8)), markers)
    np.testing.assert_allclose(good.T_cam_marker[:3, 3], T[:3, 3], atol=1e-5)
    assert np.linalg.norm(bad.T_cam_marker[:3, 3] - T[:3, 3]) > 1e-3


def test_pose_stage_ignores_calibration_for_other_size():
    from arm_client.perception.calibration import CameraCalibration
    from arm_client.perception.markers import MarkerPoseStage

    T = pose((0.02, 0.0, 0.5), (np.pi + 0.3, 0.0, 0.0))
    K848 = INTR.K.copy()
    K848[0, 2] += 104
    calibration = CameraCalibration(width=848, height=480, K=K848, dist=np.array([0.2, 0, 0, 0, 0.0]))
    (p,) = MarkerPoseStage(marker_size=0.05, calibration=calibration)(frame(np.zeros((H, W), np.uint8)),
                                                                     [_exact_marker(0, 0.05, T)])
    np.testing.assert_allclose(p.T_cam_marker, T, atol=1e-6)            # the frame's intrinsics were used


def test_draw_features_draws_on_a_copy():
    from arm_client.perception.markers import MarkerPoseStage, draw_features

    T = pose((0.0, 0.0, 0.4), (np.pi + 0.3, 0.2, 0.0))
    img, _ = render_tag(5, 0.04, T, INTR)
    markers = [_exact_marker(5, 0.04, T)]
    features = {"markers": markers, "marker_poses": MarkerPoseStage(marker_size=0.04)(frame(img), markers),
                "board": None}
    before = img.copy()
    out = draw_features(img, features, INTR)
    assert out.shape == (480, 640, 3)
    assert np.any(out != cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    np.testing.assert_array_equal(img, before)


def test_a_pose_that_does_not_fit_the_corners_is_dropped():
    from arm_client.perception.markers import Marker, MarkerPoseStage

    # exactly frontal, no noise: OpenCV's IPPE returns the identity (seen from behind), 56 px off
    corners = np.array([[279.5, 199.5], [359.5, 199.5], [359.5, 279.5], [279.5, 279.5]])
    intr = Intrinsics.from_pinhole(600, 600, 319.5, 239.5, W, H)
    blank = Frame(np.zeros((H, W), np.uint8), intr, stamp=0.0, received=0.0)
    assert MarkerPoseStage(marker_size=0.04)(blank, [Marker(id=1, corners=corners)]) == []
    noisy = corners + np.random.default_rng(0).normal(0, 0.02, corners.shape)
    (p,) = MarkerPoseStage(marker_size=0.04)(blank, [Marker(id=1, corners=noisy)])
    np.testing.assert_allclose(p.T_cam_marker[:3, 3], [0, 0, 0.3], atol=1e-3)
