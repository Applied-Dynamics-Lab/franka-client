"""Record what the robot does during an experiment, to an MCAP run directory.

    with robot.record("pick_and_place", notes="first try, no payload") as run:
        robot.move_to(position=[0.4, 0.0, 0.3])
        run.log("event", {"phase": 1})        # your own values, same clock
    print(run.run_dir)                        # $FRANKA_DATA_DIR/runs/pick_and_place/

    data = load_streams(run.run_dir)          # experiment_logger: one DataFrame per stream

Each recorded topic becomes a stream. Every numeric field of its messages is a column, with
dotted names (``position_3``, ``pose.position.x``, ``wrench.force.z``); the message's header
stamp is the ``t_s`` column. The sample timestamp is the local receive time minus the start of
the recording, so every stream shares one clock (streams have their own sample times: do not
assume they line up).

Messages are kept at most ``rate_hz`` per topic (a topic can set its own); the others are dropped
before they are decoded. The run directory holds ``samples.mcap`` (opens in Foxglove) and
``metadata.json``.

`Recording` subscribes on a node of the calling process: decoding (~0.4 ms of Python for one
``FrankaRobotState``) and the collections it causes then pause that process's other threads.
`ProcessRecording` (``robot.record()``'s default) runs the same `Recording` in a separate process
with its own node, which can then keep every message (``FrankaRobotState`` at 1 kHz); samples
logged with ``run.log()`` are sent to it and stamped with the same clock (``time.monotonic``,
system-wide).
"""

from __future__ import annotations

import os
import pickle
import socket
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from experiment_logger import ExperimentLogger, LoggingConfig
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message

from .paths import data_dir
from .robot_config import RecordingConfig

__all__ = ["ProcessRecording", "Recording", "RecordedTopic", "RecordingConfig", "flatten_message"]

STOP_TIMEOUT_S = 300.0  # ProcessRecording.stop: the process writes everything before answering
RUN_RATE = "run"  # RecordedTopic.rate_hz: the recording's rate_hz

# Best effort (matches any publisher) with a deep reader queue: a pause of the recording
# process (a collection, a slow write) delays messages instead of dropping them (1 s at 1 kHz).
RECORDING_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1000)

_SKIP_FIELDS = {"frame_id", "name"}


def flatten_message(msg, prefix: str = "") -> list[tuple[str, float]]:
    """Every numeric field of a ROS message as ``(dotted_name, value)``, in field order.

    Arrays expand to ``name_0, name_1, ...``; booleans become 0/1. Strings, ``name`` lists,
    ``frame_id``, covariances and all headers are skipped (the caller keeps the top-level stamp).
    """
    out: list[tuple[str, float]] = []
    _flatten(msg, prefix, out)
    return out


def _flatten(msg, prefix: str, out: list[tuple[str, float]]) -> None:
    for field in msg.get_fields_and_field_types():
        if field in _SKIP_FIELDS or field == "header" or "covariance" in field:
            continue
        value = getattr(msg, field)
        name = f"{prefix}{field}"
        if hasattr(value, "get_fields_and_field_types"):
            _flatten(value, f"{name}.", out)
        elif isinstance(value, (bool, int, float)):
            out.append((name, float(value)))
        elif isinstance(value, str):
            continue
        else:
            try:
                array = np.asarray(value, dtype=float).ravel()
            except (TypeError, ValueError):
                continue  # sequences of messages or strings
            out.extend((f"{name}_{i}", float(x)) for i, x in enumerate(array))


def free_run_name(output_dir: Path, name: str) -> str:
    """``name``, or ``name_2``, ``name_3``, ... if a run of that name is already in ``output_dir``."""
    candidate, n = name, 1
    while (output_dir / candidate).exists():
        n += 1
        candidate = f"{name}_{n}"
    return candidate


@dataclass(frozen=True)
class RecordedTopic:
    """One topic to record: where, its message type, and the stream it becomes."""

    topic: str
    msg_type: type
    stream: str
    rate_hz: float | None | str = RUN_RATE  # this topic's rate; None keeps every message


class Recording:
    """A recording of ``topics`` on ``node`` into an MCAP run. See the module docstring.

    Use as a context manager, or call [start][Recording.start] and [stop][Recording.stop].

    Args:
        node: the node to subscribe on (the robot's node: it is already spun).
        topics: what to record.
        name: run directory name; default ``run_<date>_<time>``. An existing run is never
            overwritten: ``name_2``, ``name_3``, ... are used instead.
        output_dir: where run directories are written; default ``$FRANKA_DATA_DIR/runs``
            (`arm_client.paths`; unset: ``data/runs`` in the current folder).
        rate_hz: keep at most this many messages per second per topic; None keeps all.
        notes: free text stored with the run.
        metadata: more values for ``metadata.json`` (parameters of the experiment, ...).
        save: False keeps the samples in memory only (``samples`` / ``to_dataframes``).
        clock: local time source, for tests.
    """

    def __init__(
        self,
        node,
        topics: Sequence[RecordedTopic],
        name: str | None = None,
        output_dir: str | Path | None = None,
        rate_hz: float | None = 100.0,
        notes: str = "",
        metadata: dict[str, Any] | None = None,
        save: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if rate_hz is not None and rate_hz <= 0:
            raise ValueError(f"rate_hz must be > 0 (or None to keep every message), got {rate_hz}")
        output_dir = Path(output_dir) if output_dir is not None else data_dir("runs")
        if save and name is not None:
            name = free_run_name(output_dir, name)
        streams = [t.stream for t in topics]
        if len(set(streams)) != len(streams):
            raise ValueError(f"Each topic needs its own stream name, got {streams}")
        for t in topics:
            if t.rate_hz is not None and t.rate_hz != RUN_RATE and not t.rate_hz > 0:
                raise ValueError(f"{t.stream}: rate_hz must be > 0, None or {RUN_RATE!r}, got {t.rate_hz}")
        self.node = node
        self.topics = tuple(topics)
        self.rate_hz = rate_hz
        self._clock = clock
        self.metadata = {
            "name": name,
            "notes": notes,
            "rate_hz": rate_hz,
            "topics": {t.stream: t.topic for t in self.topics},
            "topic_rates_hz": {t.stream: self._rate(t) for t in self.topics},
            **(metadata or {}),
        }
        config = LoggingConfig.to_file(str(output_dir), run_name=name, notes=notes) if save else LoggingConfig.in_memory()
        self._logger = ExperimentLogger(config, metadata=self.metadata)
        self._subscriptions = []
        self.t0: float | None = None
        self.counts: dict[str, int] = {t.stream: 0 for t in self.topics}

    # -- lifecycle ----------------------------------------------------------------------------

    def __enter__(self) -> Recording:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def recording(self) -> bool:
        return bool(self._subscriptions)

    def start(self) -> None:
        """Open the run and subscribe to the topics; time 0 of every stream is now."""
        if self.t0 is not None:
            raise RuntimeError("A Recording can only be started once")
        self.metadata["start_wall_time_s"] = time.time()
        self._logger.start()
        self.t0 = self._clock()
        for spec in self.topics:
            callback = self._make_callback(spec)
            self._subscriptions.append(self.node.create_subscription(spec.msg_type, spec.topic, callback, RECORDING_QOS, raw=True))

    def stop(self) -> None:
        """Unsubscribe and write the run (blocks until every sample is on disk)."""
        for subscription in self._subscriptions:
            self.node.destroy_subscription(subscription)
        self._subscriptions = []
        if self.t0 is not None:
            self._logger.stop()

    # -- samples ------------------------------------------------------------------------------

    def log(self, stream: str, values: dict[str, Any], at: float | None = None) -> None:
        """Add your own sample to ``stream`` (e.g. an event, a parameter that changed), now.

        Values are numbers, arrays or strings. ``at``: the sample's time on the recording's clock
        instead of now. Thread-safe.
        """
        if self.t0 is None:
            raise RuntimeError("Start the recording before logging to it")
        if stream in self.counts:
            raise ValueError(f"'{stream}' is a recorded topic's stream: log to another name")
        now = self._clock() if at is None else at
        self._logger.log_sample(stream, values, timestamp_s=max(now - self.t0, 0.0))

    def _rate(self, spec: RecordedTopic) -> float | None:
        return self.rate_hz if spec.rate_hz == RUN_RATE else spec.rate_hz

    def _make_callback(self, spec: RecordedTopic) -> Callable[[bytes], None]:
        next_keep = [-np.inf]
        rate = self._rate(spec)
        period = 0.0 if rate is None else 1.0 / rate

        def callback(raw: bytes) -> None:
            now = self._clock()
            if now < next_keep[0]:
                return  # not decoded: decoding is the expensive part
            # A fixed schedule (a "time since the last kept" test runs slow by a tick per
            # period); restarted after a gap longer than a period.
            next_keep[0] = next_keep[0] + period if now - next_keep[0] < period else now + period
            msg = deserialize_message(raw, spec.msg_type)
            values: dict[str, Any] = {}
            header = getattr(msg, "header", None)
            if header is not None:
                values["t_s"] = header.stamp.sec + header.stamp.nanosec * 1e-9
            values.update(flatten_message(msg))
            self._logger.log_sample(spec.stream, values, timestamp_s=now - self.t0)
            self.counts[spec.stream] += 1

        return callback

    # -- results ------------------------------------------------------------------------------

    @property
    def run_dir(self) -> Path | None:
        """Where the run is written (None when not saved)."""
        return self._logger.run_dir

    @property
    def samples(self) -> list[dict[str, Any]]:
        """The samples kept in memory."""
        return self._logger.samples

    def to_dataframes(self, streams: list[str] | None = None):
        """The samples kept in memory, one pandas DataFrame per stream."""
        return self._logger.to_dataframes(streams)

    def summary(self) -> str:
        """Samples per recorded stream, e.g. for a print at the end of a run."""
        return ", ".join(f"{stream} {n}" for stream, n in self.counts.items())


class ProcessRecording:
    """A `Recording` run by a separate process, with the same interface (saved runs only).

    The process subscribes to ``topics`` on its own node (in ``namespace``), decodes and writes
    them; the caller's process only sends the samples given to `log` (pickled over a socket, tens
    of microseconds). `start` waits until every topic flows in the process (1-2 s: it imports rclpy and discovers
    the publishers; up to 5 s), so the run starts complete.
    ``counts`` are known after `stop`. If the process dies, `log` warns once and drops samples,
    and `stop` raises.

    Args:
        namespace: ROS namespace of the recording node: relative topic names resolve in it
            (the robot node's namespace).
        topics, name, output_dir, rate_hz, notes, metadata: as for `Recording`.
        start_timeout: how long `start` waits for the process (s).
    """

    def __init__(
        self,
        namespace: str,
        topics: Sequence[RecordedTopic],
        name: str | None = None,
        output_dir: str | Path | None = None,
        rate_hz: float | None = 100.0,
        notes: str = "",
        metadata: dict[str, Any] | None = None,
        start_timeout: float = 30.0,
    ) -> None:
        # checks the arguments and builds the metadata, as the process will
        self._spec = Recording(None, topics, name=None, output_dir=output_dir, rate_hz=rate_hz, notes=notes, metadata=metadata, save=False)
        output_dir = Path(output_dir) if output_dir is not None else data_dir("runs")
        self.name = free_run_name(output_dir, name) if name is not None else None
        self._spec.metadata["name"] = self.name
        self._args = {
            "namespace": namespace,
            "topics": list(topics),
            "name": self.name,
            "output_dir": str(output_dir),
            "rate_hz": rate_hz,
            "notes": notes,
            "metadata": {k: v for k, v in self._spec.metadata.items() if k not in ("name", "notes", "rate_hz", "topics", "topic_rates_hz")},
        }
        self.topics = self._spec.topics
        self.rate_hz = rate_hz
        self.metadata = self._spec.metadata
        self.counts: dict[str, int] = {t.stream: 0 for t in self.topics}
        self.t0: float | None = None
        self.start_timeout = start_timeout
        self._run_dir: Path | None = None
        self._process: subprocess.Popen | None = None
        self._conn = None
        self._send_lock = threading.Lock()
        self._lost: str | None = None

    # -- lifecycle ----------------------------------------------------------------------------

    def __enter__(self) -> ProcessRecording:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def recording(self) -> bool:
        return self._conn is not None

    def start(self) -> None:
        """Start the recording process; returns once it is subscribed (time 0 of every stream)."""
        from multiprocessing.connection import Connection

        if self._process is not None:
            raise RuntimeError("A Recording can only be started once")
        ours, theirs = socket.socketpair()
        ours.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
        self._process = subprocess.Popen(
            [sys.executable, "-m", "arm_client.recorder_process", str(theirs.fileno())],
            pass_fds=(theirs.fileno(),),
            start_new_session=True,  # Ctrl-C in the terminal stops the caller, which then stops this
        )
        theirs.close()
        self._conn = Connection(os.dup(ours.fileno()))
        ours.close()
        try:
            self._conn.send(self._args)
            if not self._conn.poll(self.start_timeout):
                raise RuntimeError(f"The recording process did not start within {self.start_timeout:.0f} s")
            kind, *payload = self._conn.recv()
        except (EOFError, OSError, RuntimeError) as e:
            self._kill()
            raise RuntimeError(f"The recording process failed to start: {e}") from e
        if kind == "error":
            self._kill()
            raise RuntimeError(f"The recording process failed to start: {payload[0]}")
        run_dir, self.t0 = payload
        self._run_dir = Path(run_dir) if run_dir else None

    def stop(self) -> None:
        """Stop the recording process (blocks until every sample is on disk)."""
        if self._conn is None:
            return
        conn, self._conn = self._conn, None
        error = self._lost
        try:
            with self._send_lock:
                conn.send(("stop",))
            # writing a long 1 kHz run can take a while; the process only answers when done
            if not conn.poll(STOP_TIMEOUT_S):
                raise TimeoutError(f"no answer within {STOP_TIMEOUT_S:.0f} s")
            kind, *payload = conn.recv()
            if kind == "stopped":
                self.counts.update(payload[0])
            else:
                error = payload[0]
            self._process.wait(timeout=10.0)
        except (EOFError, OSError, TimeoutError, subprocess.TimeoutExpired) as e:
            error = error or f"{type(e).__name__}: {e}"
            self._kill()
        finally:
            conn.close()
        if error:
            raise RuntimeError(f"The recording process failed: {error} (run {self._run_dir})")

    def _kill(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # -- samples ------------------------------------------------------------------------------

    def log(self, stream: str, values: dict[str, Any]) -> None:
        """Add your own sample to ``stream``, stamped now (sent to the recording process).

        Values are numbers, arrays or strings. Thread-safe.
        """
        if self.t0 is None:
            raise RuntimeError("Start the recording before logging to it")
        if stream in self.counts:
            raise ValueError(f"'{stream}' is a recorded topic's stream: log to another name")
        now = time.monotonic()
        conn = self._conn
        if conn is None or self._lost:
            return
        data = pickle.dumps(("log", stream, values, now), protocol=pickle.HIGHEST_PROTOCOL)
        try:
            with self._send_lock:
                conn.send_bytes(data)
        except OSError as e:
            self._lost = f"{type(e).__name__}: {e}"
            warnings.warn(f"The recording process is gone ({self._lost}): samples are no longer recorded", stacklevel=2)

    # -- results ------------------------------------------------------------------------------

    @property
    def run_dir(self) -> Path | None:
        """Where the run is written."""
        return self._run_dir

    def summary(self) -> str:
        """Samples per recorded stream (after `stop`), e.g. for a print at the end of a run."""
        return ", ".join(f"{stream} {n}" for stream, n in self.counts.items())
