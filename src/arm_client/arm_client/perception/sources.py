"""Frame sources: where camera images come from.

Two sources give the same `Frame` (image, intrinsics, capture stamp), so a detector does not know
which one runs:

- `RealSenseSource` (``usb``): a RealSense plugged into this computer, through ``pyrealsense2``.
  No network, no compression: the lowest latency, and the easy way to develop a detector at a desk.
- `RosImageSource` (``ros``): ``sensor_msgs`` images from a driver elsewhere (``realsense2_camera``
  on the mini-PC), ``CompressedImage`` (JPEG/PNG, default) or raw ``Image``, plus ``CameraInfo``.

A source keeps only the newest frame: `read()` returns the newest frame not returned yet, and
frames replaced before anyone read them are counted in `dropped`. The ROS source decodes in
`read()` (the reader's thread), never in the subscription callback.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .frames import Frame, Intrinsics


class _LatestSlot:
    """Holds the newest item; `get()` blocks until one arrives that was not returned yet."""

    def __init__(self):
        self._cond = threading.Condition()
        self._item: Any = None
        self._fresh = False
        self.received = 0
        self.dropped = 0

    def put(self, item: Any) -> None:
        with self._cond:
            if self._fresh:
                self.dropped += 1
            self._item = item
            self._fresh = True
            self.received += 1
            self._cond.notify_all()

    def get(self, timeout: float | None) -> Any:
        with self._cond:
            if not self._cond.wait_for(lambda: self._fresh, timeout=timeout):
                return None
            self._fresh = False
            return self._item


def plausible_latency(stamp: float, now: float, max_latency: float = 1.0) -> float:
    """``now - stamp`` [s] if it is in ``[0, max_latency]``, else NaN.

    A capture stamp ahead of the host clock (negative latency, seen with the RealSense global
    timestamp over USB/IP on WSL2) or far behind it is a clock problem, not a latency: NaN makes
    `CameraSample.age()` count from the arrival instead of trusting the stamp.
    """
    latency = now - stamp
    return latency if 0.0 <= latency <= max_latency else float("nan")


class FrameSource(ABC):
    """A camera stream. Use as a context manager, or `start()` / `stop()`."""

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    def read(self, timeout: float | None = 1.0) -> Frame | None:
        """The newest frame not returned yet, waiting up to `timeout` [s]; None on timeout."""

    @property
    def received(self) -> int:
        """Frames that arrived."""
        return 0

    @property
    def dropped(self) -> int:
        """Frames replaced by a newer one before `read()` got them."""
        return 0

    @property
    def clock_rejects(self) -> int:
        """Frames whose capture stamp gave an impossible latency (see `plausible_latency`)."""
        return 0

    def __enter__(self) -> FrameSource:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


# --------------------------------------------------------------------------------------------
# ROS
# --------------------------------------------------------------------------------------------

_RAW_ENCODINGS = {
    # encoding: (channels, cv2 conversion to BGR or None)
    "bgr8": (3, None),
    "rgb8": (3, "COLOR_RGB2BGR"),
    "bgra8": (4, "COLOR_BGRA2BGR"),
    "rgba8": (4, "COLOR_RGBA2BGR"),
    "mono8": (1, None),
    "8UC1": (1, None),
    "8UC3": (3, None),
}


def decode_image(msg) -> NDArray:
    """``sensor_msgs/Image`` (8-bit encodings) → BGR `(H, W, 3)` or mono `(H, W)` uint8."""
    if msg.encoding not in _RAW_ENCODINGS:
        raise ValueError(f"unsupported image encoding {msg.encoding!r} (8-bit color or mono only)")
    channels, conversion = _RAW_ENCODINGS[msg.encoding]
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    rows = buf.reshape(msg.height, msg.step)[:, : msg.width * channels]  # drop row padding
    image = rows.reshape(msg.height, msg.width, channels) if channels > 1 else rows.reshape(msg.height, msg.width)
    if conversion is not None:
        import cv2

        image = cv2.cvtColor(image, getattr(cv2, conversion))
    return np.ascontiguousarray(image)


def decode_compressed(msg) -> NDArray:
    """``sensor_msgs/CompressedImage`` (JPEG/PNG) → BGR `(H, W, 3)` or mono `(H, W)` uint8."""
    import cv2

    image = cv2.imdecode(np.frombuffer(bytes(msg.data), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"could not decode compressed image (format {msg.format!r})")
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.dtype != np.uint8:
        raise ValueError(f"compressed image is {image.dtype}, expected uint8 (8-bit color or mono)")
    return image


def intrinsics_from_camera_info(msg) -> Intrinsics:
    """``sensor_msgs/CameraInfo`` → `Intrinsics` (K and the plumb_bob / rational_polynomial D)."""
    K = np.asarray(msg.k, dtype=float).reshape(3, 3)
    if not K[0, 0] > 0:
        raise ValueError("CameraInfo has no intrinsics (K is zero): is the camera calibrated?")
    return Intrinsics(K=K, dist=np.asarray(msg.d, dtype=float), width=int(msg.width), height=int(msg.height))


def stamp_to_sec(stamp) -> float:
    return stamp.sec + 1e-9 * stamp.nanosec


class RosImageSource(FrameSource):
    """Images from ROS topics, on a node and spin thread of its own.

    Not on ``Robot``'s node: its executor is single-threaded and also serves the 1 kHz robot
    state, which an image callback must not delay. Here the callbacks only store the latest
    message; `read()` decodes it.

    Args:
        image_topic: ``.../image_raw/compressed`` if `compressed`, else ``.../image_raw``.
        info_topic: the ``CameraInfo`` topic.
        compressed: subscribe to ``CompressedImage`` instead of ``Image``.
        node_name: name of the source's node.
    """

    def __init__(
        self,
        image_topic: str = "/camera/camera/color/image_raw/compressed",
        info_topic: str = "/camera/camera/color/camera_info",
        compressed: bool = True,
        node_name: str = "fr3_camera",
    ):
        self.image_topic = image_topic
        self.info_topic = info_topic
        self.compressed = compressed
        self.node_name = node_name
        self._slot = _LatestSlot()
        self._clock_rejects = 0
        self._intrinsics: Intrinsics | None = None
        self._info_lock = threading.Lock()
        self._node = None
        self._executor = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._owns_context = False
        self._seq = 0

    @property
    def received(self) -> int:
        return self._slot.received

    @property
    def dropped(self) -> int:
        return self._slot.dropped

    @property
    def clock_rejects(self) -> int:
        return self._clock_rejects

    @property
    def intrinsics(self) -> Intrinsics | None:
        with self._info_lock:
            return self._intrinsics

    def start(self) -> None:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image

        if not rclpy.ok():
            rclpy.init()
            self._owns_context = True
        self._node = rclpy.create_node(self.node_name)
        self._node.create_subscription(
            CompressedImage if self.compressed else Image, self.image_topic, self._on_image, qos_profile_sensor_data
        )
        self._node.create_subscription(CameraInfo, self.info_topic, self._on_info, qos_profile_sensor_data)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._stop.clear()
        self._thread = threading.Thread(target=self._spin, name=f"{self.node_name}_spin", daemon=True)
        self._thread.start()

    def _spin(self) -> None:
        while not self._stop.is_set():
            try:
                self._executor.spin_once(timeout_sec=0.1)
            except Exception:  # context shut down under us
                if self._stop.is_set():
                    return
                raise

    def _on_image(self, msg) -> None:
        self._slot.put((msg, time.monotonic(), time.time()))

    def _on_info(self, msg) -> None:
        with self._info_lock:
            if self._intrinsics is None or msg.width != self._intrinsics.width:
                self._intrinsics = intrinsics_from_camera_info(msg)

    def read(self, timeout: float | None = 1.0) -> Frame | None:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            item = self._slot.get(remaining)
            if item is None:
                return None
            intrinsics = self.intrinsics
            if intrinsics is not None:
                break
            # no CameraInfo yet: the frame is useless, wait for the next one
            if deadline is not None and time.monotonic() >= deadline:
                return None
        msg, received, wall = item
        image = decode_compressed(msg) if self.compressed else decode_image(msg)
        stamp = stamp_to_sec(msg.header.stamp)
        latency = plausible_latency(stamp, wall)
        if np.isnan(latency):
            self._clock_rejects += 1
        self._seq += 1
        return Frame(
            image=image,
            intrinsics=intrinsics,
            stamp=stamp,
            received=received,
            seq=self._seq,
            latency=latency,
            frame_id=msg.header.frame_id or "camera_color_optical_frame",
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
        if self._owns_context:
            import rclpy

            if rclpy.ok():
                rclpy.shutdown()
            self._owns_context = False


# --------------------------------------------------------------------------------------------
# USB (RealSense)
# --------------------------------------------------------------------------------------------


class RealSenseSource(FrameSource):
    """The color stream of a RealSense plugged into this computer (``pyrealsense2``).

    A thread waits for frames and keeps the newest. Intrinsics are the factory calibration of the
    stream. The stamp is the frame's global timestamp (host clock) when the camera provides it,
    else the arrival time (then `latency` is not measured: NaN).

    Args:
        serial: device serial number; None takes the first device.
        width, height, fps: color stream profile (D435f color: e.g. 640×480 or 848×480 at 30/60).
        exposure: manual color exposure (``rs.option.exposure`` value, as in realsense-viewer);
            None keeps auto exposure. Short exposure = less motion blur on the tag.
        auto_exposure_priority: False keeps the frame rate fixed in low light (auto exposure may
            otherwise lower it).
    """

    def __init__(
        self,
        serial: str | None = None,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        exposure: float | None = None,
        auto_exposure_priority: bool = False,
    ):
        self.serial = serial
        self.width = width
        self.height = height
        self.fps = fps
        self.exposure = exposure
        self.auto_exposure_priority = auto_exposure_priority
        self._slot = _LatestSlot()
        self._clock_rejects = 0
        self._pipeline = None
        self._intrinsics: Intrinsics | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._error: BaseException | None = None

    @property
    def received(self) -> int:
        return self._slot.received

    @property
    def dropped(self) -> int:
        return self._slot.dropped

    @property
    def clock_rejects(self) -> int:
        return self._clock_rejects

    @property
    def intrinsics(self) -> Intrinsics | None:
        return self._intrinsics

    def start(self) -> None:
        try:
            import pyrealsense2 as rs
        except ImportError as e:
            raise RuntimeError(
                "the usb camera source needs pyrealsense2 (pip install pyrealsense2); "
                "or use the ros source"
            ) from e

        self._rs = rs
        config = rs.config()
        if self.serial:
            config.enable_device(str(self.serial))
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        self._pipeline = rs.pipeline()
        profile = self._pipeline.start(config)

        sensor = profile.get_device().first_color_sensor()
        if sensor.supports(rs.option.auto_exposure_priority):
            sensor.set_option(rs.option.auto_exposure_priority, float(self.auto_exposure_priority))
        if self.exposure is not None:
            sensor.set_option(rs.option.enable_auto_exposure, 0.0)
            sensor.set_option(rs.option.exposure, float(self.exposure))

        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self._intrinsics = Intrinsics.from_pinhole(
            intr.fx, intr.fy, intr.ppx, intr.ppy, intr.width, intr.height, dist=list(intr.coeffs)
        )
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="realsense_frames", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        rs = self._rs
        seq = 0
        try:
            while not self._stop.is_set():
                try:
                    frames = self._pipeline.wait_for_frames(1000)
                except RuntimeError:  # timeout
                    continue
                color = frames.get_color_frame()
                if not color:
                    continue
                received, wall = time.monotonic(), time.time()
                if color.get_frame_timestamp_domain() == rs.timestamp_domain.global_time:
                    stamp = 1e-3 * color.get_timestamp()
                    latency = plausible_latency(stamp, wall)
                    if np.isnan(latency):
                        self._clock_rejects += 1
                else:
                    stamp, latency = wall, float("nan")
                seq += 1
                self._slot.put(
                    Frame(
                        image=np.asanyarray(color.get_data()).copy(),
                        intrinsics=self._intrinsics,
                        stamp=stamp,
                        received=received,
                        seq=seq,
                        latency=latency,
                        meta={"frame_number": color.get_frame_number()},
                    )
                )
        except BaseException as e:  # surfaced by read()
            self._error = e

    def read(self, timeout: float | None = 1.0) -> Frame | None:
        if self._error is not None:
            raise RuntimeError("RealSense frame thread failed") from self._error
        return self._slot.get(timeout)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except RuntimeError:
                pass
            self._pipeline = None
