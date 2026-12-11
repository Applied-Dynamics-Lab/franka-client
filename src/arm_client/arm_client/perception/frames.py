"""Camera frames and intrinsics, independent of where the frame came from (no ROS, no RealSense)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics with OpenCV distortion coefficients.

    Attributes:
        K: `(3, 3)` camera matrix.
        dist: distortion coefficients in OpenCV order (k1, k2, p1, p2, k3, ...); may be empty.
        width, height: image size [px] the intrinsics are for.
    """

    K: NDArray
    dist: NDArray
    width: int
    height: int

    @classmethod
    def from_pinhole(
        cls, fx: float, fy: float, cx: float, cy: float, width: int, height: int, dist=()
    ) -> Intrinsics:
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
        return cls(K=K, dist=np.asarray(dist, dtype=float), width=int(width), height=int(height))

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])


@dataclass(frozen=True)
class Frame:
    """One image with what is needed to use it.

    Attributes:
        image: `(H, W, 3)` BGR uint8 (OpenCV order) or `(H, W)` mono uint8.
        intrinsics: intrinsics of `image`.
        stamp: capture time [s], on the source's clock: ``time.time()``-like (epoch) for both the
            RealSense global timestamp (``usb``) and the ROS header stamp (``ros``, the mini-PC
            clock, so the two machines must be synced for `latency` to mean anything).
        received: when the client got the frame (``time.monotonic()``) [s].
        seq: frame counter of the source.
        latency: ``time.time() - stamp`` when the frame was received [s].
        frame_id: camera optical frame name.
    """

    image: NDArray
    intrinsics: Intrinsics
    stamp: float
    received: float
    seq: int = 0
    latency: float = float("nan")
    frame_id: str = "camera_color_optical_frame"
    meta: dict = field(default_factory=dict)

    @property
    def is_color(self) -> bool:
        return self.image.ndim == 3

    def gray(self) -> NDArray:
        """The image as `(H, W)` uint8 mono."""
        if self.image.ndim == 2:
            return self.image
        import cv2

        return cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
