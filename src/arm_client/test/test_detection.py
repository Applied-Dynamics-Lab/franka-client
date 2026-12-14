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
