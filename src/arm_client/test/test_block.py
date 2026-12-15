"""arm_client.perception.block: tag pose in the camera → block pose and tilt in the robot base."""

import numpy as np
import pytest
from arm_client.perception import MarkerPose
from arm_client.perception.block import BlockTracker
from arm_client.perception.calibration import CameraCalibration
from arm_client.perception.detection import detector_from_dict
from scipy.spatial.transform import Rotation

SIZE_X, TAG = 0.10, 0.04
T_BASE_CAM = np.eye(4)                                               # camera at +x of the block, looking along -x
T_BASE_CAM[:3, :3] = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], float)
T_BASE_CAM[:3, 3] = [1.1, 0.0, 0.35]
CALIBRATION = CameraCalibration(width=640, height=480, K=np.eye(3), dist=np.zeros(5), T_base_cam=T_BASE_CAM)

# the printed tag's corners TL, TR, BR, BL in the block frame (block centre), its top towards the block's +z
CORNERS = {
    20: [[SIZE_X / 2, y, z] for y, z in [(-0.02, 0.02), (0.02, 0.02), (0.02, -0.02), (-0.02, -0.02)]],
    21: [[-SIZE_X / 2, y, z] for y, z in [(0.02, 0.02), (-0.02, 0.02), (-0.02, -0.02), (0.02, -0.02)]],
}


def block_pose(tilt_deg, yaw_deg=0.0, t=(0.45, 0.02, 0.33)):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("ZX", [yaw_deg, tilt_deg], degrees=True).as_matrix()
    T[:3, 3] = t
    return T


def seen(tag, T_base_block, ambiguity=0.1):
    """What marker_poses gives for this block: the tag frame from its corners (x right, y up, z out)."""
    tl, tr, br, bl = np.array(CORNERS[tag])
    T_block_tag = np.eye(4)
    x, y = (tr - tl) / TAG, (tl - bl) / TAG
    T_block_tag[:3, :3] = np.column_stack([x, y, np.cross(x, y)])
    T_block_tag[:3, 3] = (tl + br) / 2
    T = np.linalg.inv(T_BASE_CAM) @ T_base_block @ T_block_tag
    return MarkerPose(id=tag, T_cam_marker=T, size=TAG, error=0.1, ambiguity=ambiguity)


def tracker(**kwargs):
    return BlockTracker(**{"size_x": SIZE_X, "tags": {20: "+x", 21: "-x"}, "calibration": CALIBRATION, **kwargs})


@pytest.mark.parametrize("tag", [20, 21])
@pytest.mark.parametrize("tilt, yaw", [(0, 0), (30, 0), (-90, 0), (45, 8)])
def test_block_pose_and_tilt_in_the_base_frame(tag, tilt, yaw):
    T = block_pose(tilt, yaw)
    block = tracker()(None, [seen(tag, T)])
    np.testing.assert_allclose(block.T_base_block, T, atol=1e-9)
    assert np.rad2deg(block.tilt) == pytest.approx(tilt, abs=1e-6)


def test_other_tags_are_not_the_block():
    other = MarkerPose(id=3, T_cam_marker=np.eye(4), size=TAG, error=0.1, ambiguity=0.0)
    assert tracker()(None, [other]) is None
    assert tracker()(None, []) is None


def test_the_least_ambiguous_tag_wins():
    good, bad = block_pose(10), block_pose(40)
    block = tracker()(None, [seen(20, bad, ambiguity=0.9), seen(21, good, ambiguity=0.2)])
    assert block.tag == 21 and np.rad2deg(block.tilt) == pytest.approx(10)


def test_block_refuses_missing_measurements():
    with pytest.raises(ValueError, match="size_x"):
        tracker(size_x=None)
    with pytest.raises(ValueError, match="fr3 calibrate extrinsics"):
        tracker(calibration=CameraCalibration())
    with pytest.raises(ValueError, match="fr3 calibrate extrinsics"):
        tracker(calibration=None)
    with pytest.raises(ValueError, match="face"):
        tracker(tags={20: "top"})


def test_block_is_a_branch_of_the_detector():
    config = {"stages": [{"type": "apriltags"}, {"type": "marker_poses", "marker_size": TAG},
                         {"type": "block", "branch": "block", "size_x": SIZE_X, "tags": {20: "+x"}}]}
    assert [s.provides for s in detector_from_dict(config, calibration=CALIBRATION).stages] == ["markers", "marker_poses"]
    full = detector_from_dict(config, branches={"block"}, calibration=CALIBRATION)
    assert [s.provides for s in full.stages] == ["markers", "marker_poses", "block"]
