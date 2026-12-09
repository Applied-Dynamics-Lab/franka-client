"""Fixed-rate loop timing on the monotonic clock."""

from __future__ import annotations

import time
from collections.abc import Callable


class FixedRateClock:
    """Ticks every `period` seconds on an absolute schedule (no drift).

    `wait()` sleeps until the next tick. When the caller is late by more than a period, the missed
    ticks are skipped and the schedule restarts from now; the overrun is reported.

    Args:
        period: tick period [s].
        now, sleep: time source and sleep function (tests inject fakes).
    """

    def __init__(
        self,
        period: float,
        now: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if period <= 0:
            raise ValueError(f"period must be > 0, got {period}")
        self.period = period
        self._now = now
        self._sleep = sleep
        self.t0: float | None = None
        self._next: float | None = None
        self.ticks = 0
        self.missed = 0

    def start(self) -> float:
        """Time 0 of the schedule; the first tick is one period later."""
        self.t0 = self._now()
        self._next = self.t0 + self.period
        self.ticks = 0
        self.missed = 0
        return self.t0

    def elapsed(self) -> float:
        if self.t0 is None:
            raise RuntimeError("start() the clock first")
        return self._now() - self.t0

    def wait(self) -> float:
        """Sleep until the next tick. Returns the lateness [s]: >0 when the tick was already past."""
        if self._next is None:
            raise RuntimeError("start() the clock first")
        now = self._now()
        lateness = now - self._next
        if lateness < 0:
            self._sleep(-lateness)
            self._next += self.period
        elif lateness < self.period:
            self._next += self.period
        else:
            skipped = int(lateness // self.period)
            self.missed += skipped
            self._next = now + self.period
        self.ticks += 1
        return max(lateness, 0.0)
