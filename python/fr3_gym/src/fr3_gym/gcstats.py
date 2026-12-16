"""Python garbage collections, timed: a collection stops every thread of the process.

A full (generation 2) collection of a process holding many objects takes tens to hundreds of
milliseconds, during which the control loop, the ROS callbacks and the recorder all stand still.
`GcMonitor` times every collection (``gc.callbacks``); `FR3Env` logs the time spent since the
previous step on the ``obs`` stream (``gc_ms``, ``gc_gen``), so a late loop can be matched with a
collection. `FR3Env(gc_during_episode="freeze" | "off")` keeps the full collections out of an episode.
"""

from __future__ import annotations

import gc
import threading
import time


class GcMonitor:
    """Time spent in garbage collections, accumulated until `take()`. One per process (`instance()`)."""

    _instance: GcMonitor | None = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._start = 0.0
        self._ms = 0.0
        self._gen = -1
        self._count = 0
        gc.callbacks.append(self._callback)

    @classmethod
    def instance(cls) -> GcMonitor:
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _callback(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._start = time.perf_counter()
        else:
            self._ms += (time.perf_counter() - self._start) * 1e3
            self._gen = max(self._gen, int(info.get("generation", -1)))
            self._count += 1

    def take(self) -> tuple[float, int, int]:
        """`(milliseconds, highest generation, collections)` since the last call; generation -1: none."""
        out = (self._ms, self._gen, self._count)
        self._ms, self._gen, self._count = 0.0, -1, 0
        return out


class GcPause:
    """Garbage collection during an episode, between `pause()` and `resume()` (process-wide).

    Modes:
    - ``"on"``: as usual (nothing done);
    - ``"freeze"``: a full collection, then ``gc.freeze()``: the objects that exist at the start
      (modules, ROS, models: ~200k objects, a 50 ms full collection on the client) are no longer
      scanned, so collections during the episode only look at new objects (~1 ms). The collector
      stays on. ``gc.unfreeze()`` at the end (CPython 3.12 keeps a few hundred of its own objects
      there after any full collection: a nonzero `gc.get_freeze_count()` is normal).
    - ``"off"``: a full collection, then the collector off; reference counting still frees almost
      everything, reference cycles wait for the collection at `resume()`.
    """

    MODES = ("on", "freeze", "off")

    def __init__(self, mode: str = "on") -> None:
        if mode not in self.MODES:
            raise ValueError(f"gc_during_episode must be one of {self.MODES}, got {mode!r}")
        self.mode = mode
        self._paused = False
        self._was_enabled = True

    def pause(self) -> None:
        if self._paused or self.mode == "on":
            return
        gc.collect()
        if self.mode == "freeze":
            gc.freeze()
        else:
            self._was_enabled = gc.isenabled()
            gc.disable()
        self._paused = True

    def resume(self) -> None:
        if not self._paused:
            return
        self._paused = False
        if self.mode == "freeze":
            gc.unfreeze()
        elif self._was_enabled:
            gc.enable()
        gc.collect()
