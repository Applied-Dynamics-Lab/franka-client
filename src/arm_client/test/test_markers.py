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
