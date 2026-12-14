"""`Camera`: a frame source plus a detector, on one worker thread.

    camera = Camera(make_source(CameraConfig.from_yaml()), detector=my_detector)
    with camera:
        camera.wait_until_ready()
        sample = camera.latest()          # newest frame + detector result
        sample.age()                      # capture → now [s]

The worker reads the newest frame (frames that arrive while the detector runs are dropped,
counted in `stats()`), runs the detector on it, and keeps the result. Readers (a 50 Hz policy
loop, a preview) never wait for the detector: they take the latest sample and check its age.
A detector exception skips that frame (counted; the last one is kept in `stats().last_error`),
so a broken detector shows up as a stale sample, not a dead thread.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import numpy as np

from .frames import Frame
from .sources import FrameSource

T = TypeVar("T")
Detector = Callable[[Frame], Any]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraSample(Generic[T]):
    """A frame and what the detector found in it.

    Attributes:
        frame: the frame.
        result: the detector's output (None without a detector).
        processed: when the detector finished (``time.monotonic()``) [s].
        detect_time: detector run time [s].
    """

    frame: Frame
    result: T | None
    processed: float
    detect_time: float

    @property
    def latency(self) -> float:
        """Capture → result [s] (NaN if the source does not measure capture → arrival)."""
        return self.frame.latency + (self.processed - self.frame.received)

    def age(self, now: float | None = None) -> float:
        """Capture → `now` (``time.monotonic()``, default: now) [s].

        Without a capture-to-arrival measurement (NaN latency), counted from the arrival.
        """
        now = time.monotonic() if now is None else now
        transport = self.frame.latency if np.isfinite(self.frame.latency) else 0.0
        return now - self.frame.received + transport


@dataclass(frozen=True)
class CameraStats:
    """Over the last `window` processed frames.

    Attributes:
        rate: processed frames per second [Hz].
        latency_mean, latency_max: capture → result [s] (NaN if not measured).
        detect_mean: detector run time [s].
        received: frames the source got (since start).
        dropped: frames replaced before they were processed (since start).
        processed: frames run through the detector (since start).
        errors: detector exceptions (since start).
        last_error: the last one, as text.
    """

    rate: float
    latency_mean: float
    latency_max: float
    detect_mean: float
    received: int
    dropped: int
    processed: int
    errors: int
    last_error: str | None

    def summary(self) -> str:
        ms = lambda s: f"{1e3 * s:.1f}" if np.isfinite(s) else "n/a"  # noqa: E731
        text = (
            f"{self.rate:.1f} Hz, latency {ms(self.latency_mean)} ms (max {ms(self.latency_max)}), "
            f"detect {ms(self.detect_mean)} ms, dropped {self.dropped}/{self.received}"
        )
        if self.errors:
            text += f", {self.errors} detector errors (last: {self.last_error})"
        return text


class Camera:
    """A `FrameSource` and an optional detector, run on a worker thread.

    Args:
        source: where frames come from (`make_source`).
        detector: called on each processed frame, ``detector(frame) -> result``; None keeps the
            frames only (preview, recording).
        on_sample: called on the worker thread after each frame (e.g. to log it); keep it short.
            Can be replaced while running (e.g. one recording per episode).
        window: frames the statistics are computed over.
    """

    def __init__(
        self,
        source: FrameSource,
        detector: Detector | None = None,
        on_sample: Callable[[CameraSample], None] | None = None,
        window: int = 60,
    ):
        self.source = source
        self.detector = detector
        self.on_sample = on_sample
        self._lock = threading.Condition()
        self._latest: CameraSample | None = None
        self._history: collections.deque[CameraSample] = collections.deque(maxlen=window)
        self._processed = 0
        self._errors = 0
        self._last_error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- lifecycle ----------------------------------------------------------------------------

    def start(self) -> Camera:
        if self._thread is not None:
            return self
        self.source.start()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="camera_worker", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.source.stop()

    def __enter__(self) -> Camera:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- worker -------------------------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self.source.read(timeout=0.2)
            except Exception as e:  # decoding error, source failure: keep going, count it
                self._record_error(e)
                time.sleep(0.05)
                continue
            if frame is None:
                continue
            t0 = time.monotonic()
            result = None
            if self.detector is not None:
                try:
                    result = self.detector(frame)
                except Exception as e:
                    self._record_error(e)
                    continue
            t1 = time.monotonic()
            sample = CameraSample(frame=frame, result=result, processed=t1, detect_time=t1 - t0)
            with self._lock:
                self._latest = sample
                self._history.append(sample)
                self._processed += 1
                self._lock.notify_all()
            callback = self.on_sample  # read once: may be swapped from another thread
            if callback is not None:
                try:
                    callback(sample)
                except Exception as e:
                    self._record_error(e)

    def _record_error(self, e: Exception) -> None:
        with self._lock:
            first = self._errors == 0
            self._errors += 1
            self._last_error = f"{type(e).__name__}: {e}"
        if first:
            logger.exception("camera: %s (further errors only counted)", self._last_error)

    # -- readers ------------------------------------------------------------------------------

    def latest(self) -> CameraSample | None:
        """The newest processed sample, or None before the first."""
        with self._lock:
            return self._latest

    def wait_for_sample(self, timeout: float | None = 1.0, newer_than: CameraSample | None = None) -> CameraSample | None:
        """Wait for a sample newer than `newer_than` (any, if None); None on timeout."""
        def ready():
            return self._latest is not None and (newer_than is None or self._latest.frame is not newer_than.frame)

        with self._lock:
            if not self._lock.wait_for(ready, timeout=timeout):
                return None
            return self._latest

    def wait_until_ready(self, timeout: float = 5.0) -> CameraSample:
        """Wait for the first sample; raises `TimeoutError` (with the source's state) if none."""
        sample = self.wait_for_sample(timeout=timeout)
        if sample is None:
            detail = f"{self.source.received} frames received"
            if self._last_error:
                detail += f", last error: {self._last_error}"
            raise TimeoutError(f"no camera frame processed within {timeout:.1f} s ({detail})")
        return sample

    def stats(self) -> CameraStats:
        with self._lock:
            history = list(self._history)
            processed, errors, last_error = self._processed, self._errors, self._last_error
        if len(history) >= 2:
            span = history[-1].processed - history[0].processed
            rate = (len(history) - 1) / span if span > 0 else float("nan")
        else:
            rate = float("nan")
        latencies = np.array([s.latency for s in history]) if history else np.array([np.nan])
        finite = latencies[np.isfinite(latencies)]
        return CameraStats(
            rate=rate,
            latency_mean=float(finite.mean()) if finite.size else float("nan"),
            latency_max=float(finite.max()) if finite.size else float("nan"),
            detect_mean=float(np.mean([s.detect_time for s in history])) if history else float("nan"),
            received=self.source.received,
            dropped=self.source.dropped,
            processed=processed,
            errors=errors,
            last_error=last_error,
        )


def sample_logger(recording, stream: str = "camera") -> Callable[[CameraSample], None]:
    """``on_sample`` callback logging every processed frame to `recording` (``Recording.log``).

    Values: capture stamp, latency, detect time, frame number, and the detector result's
    ``as_dict()`` if it has one (`BlockEstimate`: ``visible``, ``block_pos``, ``tilt``, ...).
    At the camera rate, independent of the env's ticks: the data for the camera's noise,
    latency and dropout model.
    """

    def log(sample: CameraSample) -> None:
        values = {
            "stamp": sample.frame.stamp,
            "latency": sample.latency,
            "detect_time": sample.detect_time,
            "seq": float(sample.frame.seq),
        }
        as_dict = getattr(sample.result, "as_dict", None)
        if callable(as_dict):
            values.update(as_dict())
        recording.log(stream, values)

    return log
