"""arm_client.perception without a camera: decoding, sources, the Camera worker, the config."""

import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from arm_client.perception import (
    Camera,
    CameraConfig,
    CameraSample,
    Frame,
    FrameSource,
    Intrinsics,
    RealSenseSource,
    RosImageSource,
    make_source,
)
from arm_client.perception.config import default_config_path
from arm_client.perception.sources import (
    _LatestSlot,
    decode_compressed,
    decode_image,
    intrinsics_from_camera_info,
    plausible_latency,
)

INTR = Intrinsics.from_pinhole(600.0, 601.0, 320.0, 240.0, 640, 480)


def test_intrinsics_from_pinhole():
    assert INTR.K.tolist() == [[600.0, 0.0, 320.0], [0.0, 601.0, 240.0], [0.0, 0.0, 1.0]]
    assert (INTR.fx, INTR.fy, INTR.cx, INTR.cy) == (600.0, 601.0, 320.0, 240.0)
    assert INTR.dist.shape == (0,)


# -- decoding ROS messages ----------------------------------------------------------------------


def _image_msg(image, encoding, pad=0):
    h, w = image.shape[:2]
    rows = image.reshape(h, -1)
    step = rows.shape[1] + pad
    data = np.zeros((h, step), np.uint8)
    data[:, : rows.shape[1]] = rows
    return SimpleNamespace(height=h, width=w, step=step, encoding=encoding, data=data.tobytes())


def test_decode_image_rgb_with_row_padding():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, (4, 5, 3), dtype=np.uint8)
    bgr = decode_image(_image_msg(rgb, "rgb8", pad=3))
    np.testing.assert_array_equal(bgr, rgb[:, :, ::-1])


def test_decode_image_mono_and_bgr():
    mono = np.arange(12, dtype=np.uint8).reshape(3, 4)
    np.testing.assert_array_equal(decode_image(_image_msg(mono, "mono8")), mono)
    bgr = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    np.testing.assert_array_equal(decode_image(_image_msg(bgr, "bgr8")), bgr)


def test_decode_image_rejects_16bit():
    with pytest.raises(ValueError, match="unsupported"):
        decode_image(_image_msg(np.zeros((2, 2), np.uint8), "16UC1"))


def test_decode_compressed_png_exact_and_jpeg_close():
    y, x = np.mgrid[0:48, 0:64]
    bgr = np.stack([3 * x, 4 * y, 2 * (x + y)], axis=-1).astype(np.uint8)  # smooth, like a camera image
    png = SimpleNamespace(format="bgr8; png compressed bgr8", data=cv2.imencode(".png", bgr)[1].tobytes())
    np.testing.assert_array_equal(decode_compressed(png), bgr)
    jpg = SimpleNamespace(format="jpeg", data=cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
    decoded = decode_compressed(jpg)
    assert decoded.shape == bgr.shape and np.abs(decoded.astype(int) - bgr).mean() < 4


def test_decode_compressed_garbage_raises():
    with pytest.raises(ValueError, match="could not decode"):
        decode_compressed(SimpleNamespace(format="jpeg", data=b"not an image"))


def test_intrinsics_from_camera_info():
    info = SimpleNamespace(k=INTR.K.ravel().tolist(), d=[0.1, -0.2, 0.0, 0.0, 0.01], width=640, height=480)
    intr = intrinsics_from_camera_info(info)
    np.testing.assert_array_equal(intr.K, INTR.K)
    assert intr.dist.tolist() == [0.1, -0.2, 0.0, 0.0, 0.01] and (intr.width, intr.height) == (640, 480)
    with pytest.raises(ValueError, match="K is zero"):
        intrinsics_from_camera_info(SimpleNamespace(k=[0.0] * 9, d=[], width=640, height=480))


# -- latest-frame slot --------------------------------------------------------------------------


def test_latest_slot_keeps_newest_and_counts_drops():
    slot = _LatestSlot()
    assert slot.get(timeout=0.0) is None
    for i in range(3):
        slot.put(i)
    assert slot.get(timeout=0.0) == 2
    assert slot.get(timeout=0.0) is None  # already returned
    assert (slot.received, slot.dropped) == (3, 2)


# -- Camera worker ------------------------------------------------------------------------------


class FakeSource(FrameSource):
    """Produces frames at `rate` Hz on its own thread, like a camera."""

    def __init__(self, rate=200.0, latency=0.004):
        self.rate, self.latency = rate, latency
        self._slot = _LatestSlot()
        self._stop = threading.Event()
        self.started = self.stopped = False

    @property
    def received(self):
        return self._slot.received

    @property
    def dropped(self):
        return self._slot.dropped

    def start(self):
        self.started = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        seq = 0
        while not self._stop.is_set():
            seq += 1
            image = np.full((8, 8), seq % 256, np.uint8)
            self._slot.put(Frame(image, INTR, stamp=time.time() - self.latency, received=time.monotonic(),
                                 seq=seq, latency=self.latency))
            time.sleep(1.0 / self.rate)

    def read(self, timeout=1.0):
        return self._slot.get(timeout)

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.stopped = True


def test_camera_runs_detector_on_latest_frame():
    source = FakeSource(rate=200.0)
    with Camera(source, detector=lambda f: int(f.image[0, 0])) as camera:
        first = camera.wait_until_ready(timeout=2.0)
        later = camera.wait_for_sample(timeout=1.0, newer_than=first)
        assert later is not None and later.frame.seq > first.frame.seq
        assert later.result == later.frame.seq % 256
        assert later.latency >= source.latency
        assert 0.0 <= later.age() < 1.0
    assert source.started and source.stopped


def test_slow_detector_drops_frames_and_stats_report_it():
    source = FakeSource(rate=200.0)

    def slow(frame):
        time.sleep(0.02)
        return frame.seq

    with Camera(source, detector=slow) as camera:
        camera.wait_until_ready(timeout=2.0)
        time.sleep(0.3)
        stats = camera.stats()
    assert stats.dropped > 0 and stats.processed > 3
    assert 20.0 < stats.rate < 60.0  # ~1/(20 ms + overhead), well below the 200 Hz source
    assert stats.detect_mean >= 0.02 and stats.latency_mean >= stats.detect_mean
    assert "Hz" in stats.summary()


def test_detector_errors_are_counted_and_the_worker_keeps_going():
    calls = {"n": 0}

    def flaky(frame):
        calls["n"] += 1
        if calls["n"] % 2:
            raise RuntimeError("tag not found")
        return "ok"

    with Camera(FakeSource(rate=200.0), detector=flaky) as camera:
        assert camera.wait_until_ready(timeout=2.0).result == "ok"
        time.sleep(0.05)
        stats = camera.stats()
    assert stats.errors >= 1 and "tag not found" in stats.last_error


def test_wait_until_ready_times_out_without_frames():
    class Silent(FakeSource):
        def _run(self):
            pass

    with Camera(Silent()) as camera:
        with pytest.raises(TimeoutError, match="0 frames received"):
            camera.wait_until_ready(timeout=0.2)
        assert camera.latest() is None


def test_age_counts_from_arrival_when_latency_is_unknown():
    from arm_client.perception import CameraSample

    frame = Frame(np.zeros((2, 2), np.uint8), INTR, stamp=0.0, received=10.0)  # latency NaN
    sample = CameraSample(frame, None, processed=10.01, detect_time=0.0)
    assert sample.age(now=10.5) == pytest.approx(0.5)
    assert np.isnan(sample.latency)


# -- config -------------------------------------------------------------------------------------


def test_impossible_latency_becomes_nan():
    # RealSense global_time over USB/IP on WSL gave stamps ahead of the host clock (negative latency)
    assert plausible_latency(10.0, 10.02) == pytest.approx(0.02)
    assert np.isnan(plausible_latency(10.0, 9.95))      # stamp in the future
    assert np.isnan(plausible_latency(10.0, 12.0))      # over max_latency
    assert FakeSource().clock_rejects == 0
    frame = Frame(np.zeros((2, 2), np.uint8), INTR, stamp=10.0, received=100.0, latency=float("nan"))
    sample = CameraSample(frame=frame, result=None, processed=100.0, detect_time=0.0)
    assert sample.age(now=100.5) == pytest.approx(0.5)  # counted from arrival


def test_repo_config_loads_and_selects_source():
    config = CameraConfig.from_yaml(default_config_path())
    assert config.source in ("usb", "ros")
    assert isinstance(make_source(CameraConfig.from_yaml(source="usb")), RealSenseSource)
    ros = make_source(CameraConfig.from_yaml(source="ros"))
    assert isinstance(ros, RosImageSource) and ros.compressed and ros.image_topic.endswith("/compressed")


def test_config_rejects_unknown_keys_and_sources():
    with pytest.raises(ValueError, match="unknown"):
        CameraConfig.from_dict({"source": "usb", "usb": {"fsp": 30}})
    with pytest.raises(ValueError, match="unknown camera config keys"):
        CameraConfig.from_dict({"sauce": "usb"})
    with pytest.raises(ValueError, match="must be one of"):
        CameraConfig.from_dict({"source": "gige"})


# -- ROS source, in-process ---------------------------------------------------------------------


@pytest.fixture
def ros_node():
    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    rclpy.init()
    node = rclpy.create_node("test_perception_pub")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    yield node
    node.destroy_node()
    rclpy.shutdown()


def test_ros_source_decodes_compressed_frames_once_camera_info_arrived(ros_node):
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, CompressedImage

    image_pub = ros_node.create_publisher(CompressedImage, "/test_cam/image_raw/compressed", qos_profile_sensor_data)
    info_pub = ros_node.create_publisher(CameraInfo, "/test_cam/camera_info", qos_profile_sensor_data)
    bgr = np.zeros((48, 64, 3), np.uint8)
    bgr[10:20, 30:40] = (0, 0, 255)

    def image_msg():
        msg = CompressedImage()
        msg.header.stamp = ros_node.get_clock().now().to_msg()
        msg.header.frame_id = "test_optical"
        msg.format = "bgr8; png compressed bgr8"
        msg.data = cv2.imencode(".png", bgr)[1].tobytes()
        return msg

    info = CameraInfo(width=64, height=48)
    info.k = [50.0, 0.0, 32.0, 0.0, 50.0, 24.0, 0.0, 0.0, 1.0]

    source = RosImageSource("/test_cam/image_raw/compressed", "/test_cam/camera_info", node_name="test_cam_src")
    with source:
        deadline = time.monotonic() + 5.0
        while source.received == 0 and time.monotonic() < deadline:  # wait for discovery
            image_pub.publish(image_msg())
            time.sleep(0.05)
        assert source.received > 0
        assert source.read(timeout=0.2) is None  # frames without CameraInfo are not usable
        frame = None
        while frame is None and time.monotonic() < deadline:
            info_pub.publish(info)
            image_pub.publish(image_msg())
            frame = source.read(timeout=0.1)
    assert frame is not None
    np.testing.assert_array_equal(frame.image, bgr)
    assert frame.intrinsics.fx == 50.0 and frame.frame_id == "test_optical"
    assert 0.0 <= frame.latency < 1.0
