"""arm_client.perception.detection without a camera: the Detector interface, the Pipeline, the factory."""

import numpy as np
from arm_client.perception import Detector, Frame, Intrinsics

INTR = Intrinsics.from_pinhole(600.0, 600.0, 2.0, 2.0, 4, 4)
FRAME = Frame(np.zeros((4, 4), np.uint8), INTR, stamp=0.0, received=0.0)


def test_functions_and_classes_are_detectors():
    class Mean:
        def __call__(self, frame: Frame) -> float:
            return float(frame.image.mean())

    assert isinstance(Mean(), Detector)
    assert isinstance(lambda f: 1, Detector)
    assert not isinstance(42, Detector)
