"""arm_client.perception.detection without a camera: the Detector interface, the Pipeline, the factory."""

import numpy as np
import pytest
from arm_client.perception import Detector, Frame, Intrinsics, Pipeline

INTR = Intrinsics.from_pinhole(600.0, 600.0, 2.0, 2.0, 4, 4)
FRAME = Frame(np.zeros((4, 4), np.uint8), INTR, stamp=0.0, received=0.0)


def test_functions_and_classes_are_detectors():
    class Mean:
        def __call__(self, frame: Frame) -> float:
            return float(frame.image.mean())

    assert isinstance(Mean(), Detector)
    assert isinstance(lambda f: 1, Detector)
    assert not isinstance(42, Detector)


class _Stage:
    def __init__(self, requires, provides, fn=lambda frame, upstream: None):
        self.requires, self.provides, self._fn = requires, provides, fn

    def __call__(self, frame, upstream):
        return self._fn(frame, upstream)


def test_pipeline_passes_features_in_order_and_keeps_all():
    out = Pipeline([_Stage(None, "a", lambda f, u: 2), _Stage("a", "b", lambda f, u: u * 10)])(FRAME)
    assert out == {"a": 2, "b": 20} and list(out) == ["a", "b"]


def test_pipeline_branches_read_any_earlier_feature():
    stages = [_Stage(None, "a", lambda f, u: 1), _Stage(None, "c", lambda f, u: 5), _Stage("a", "b", lambda f, u: u + 1)]
    assert Pipeline(stages)(FRAME) == {"a": 1, "c": 5, "b": 2}


def test_pipeline_rejects_missing_feature_and_duplicates():
    with pytest.raises(ValueError, match="'b' requires 'x'"):
        Pipeline([_Stage(None, "a"), _Stage("x", "b")])
    with pytest.raises(ValueError, match="'a'"):
        Pipeline([_Stage(None, "a"), _Stage("a", "a")])
    with pytest.raises(ValueError):
        Pipeline([])


def test_pipeline_is_a_detector():
    assert isinstance(Pipeline([_Stage(None, "a")]), Detector)


# -- factory: make_detector / detector_from_dict ---------------------------------------------------

SIZED = {
    "stages": [
        {"type": "apriltags", "decimate": 2.0},
        {"type": "marker_poses", "marker_size": 0.04},
        {"type": "charuco", "branch": "calibration", "squares": [7, 5], "square_size": 0.035,
         "marker_size": 0.0245},
    ]
}


def test_repo_detector_config_needs_measured_sizes():
    pytest.importorskip("apriltag")  # shortcut: until apriltag is in the humble env
    from arm_client.perception import make_detector

    with pytest.raises(ValueError, match="marker_size"):
        make_detector()


def test_branches_are_built_only_on_request():
    pytest.importorskip("apriltag")  # shortcut: until apriltag is in the humble env
    from arm_client.perception.detection import detector_from_dict

    assert [s.provides for s in detector_from_dict(SIZED).stages] == ["markers", "marker_poses"]
    full = detector_from_dict(SIZED, branches={"calibration"})
    assert [s.provides for s in full.stages] == ["markers", "marker_poses", "board"]


def test_calibration_is_passed_to_stages_that_take_it():
    from arm_client.perception.calibration import CameraCalibration
    from arm_client.perception.detection import detector_from_dict

    calibration = CameraCalibration(width=640, height=480, K=np.eye(3), dist=np.zeros(5))
    (stage,) = detector_from_dict({"stages": SIZED["stages"][2:]}, branches={"calibration"},
                                  calibration=calibration).stages
    assert stage.calibration is calibration


def test_make_detector_rejects_bad_order_and_unknown_keys():
    from arm_client.perception.detection import detector_from_dict

    with pytest.raises(ValueError, match="marker_poses"):
        detector_from_dict({"stages": [{"type": "marker_poses", "marker_size": 0.04}]})
    with pytest.raises(ValueError, match="nope"):
        detector_from_dict({"stages": [{"type": "nope"}]})
    with pytest.raises(ValueError, match="threshold"):
        detector_from_dict({"stages": [{"type": "charuco", "square_size": 0.035, "marker_size": 0.0245,
                                        "threshold": 3}]})
    with pytest.raises(ValueError, match="pipeline"):
        detector_from_dict({"pipeline": []})


def test_pipeline_on_blank_frame_returns_empty_features():
    pytest.importorskip("apriltag")  # shortcut: until apriltag is in the humble env
    import time

    from arm_client.perception import Camera, FrameSource
    from arm_client.perception.detection import detector_from_dict

    class BlankSource(FrameSource):
        def start(self):
            pass

        def stop(self):
            pass

        def read(self, timeout=1.0):
            time.sleep(0.01)
            now = time.time()
            return Frame(np.full((480, 640), 128, np.uint8), Intrinsics.from_pinhole(600, 600, 320, 240, 640, 480),
                         stamp=now, received=time.monotonic())

    camera = Camera(BlankSource(), detector=detector_from_dict(SIZED)).start()
    try:
        sample = camera.wait_until_ready(timeout=2.0)
        assert sample.result == {"markers": [], "marker_poses": []}
        assert camera.stats().errors == 0
    finally:
        camera.stop()
