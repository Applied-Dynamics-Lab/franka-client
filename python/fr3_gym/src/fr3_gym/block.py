"""The block, from the camera, as the policy sees it.

`BlockReader` turns the camera's latest estimate (``arm_client.perception``: a ``Camera`` running a
``BlockTracker``) into a `BlockObservation` at each env tick. Duck-typed, no arm_client import:
the camera needs ``latest()`` returning a sample with ``result`` (a ``BlockEstimate``: ``visible``,
``position``, ``quat``, ``tilt``, ``edge_y``, ``tag_ids``, ``error``), ``frame.stamp``,
``frame.seq``, ``frame.received``, ``frame.latency`` and ``latency``.

What the policy gets (contact_lab's names and conventions, see ``arm_client.perception.block``):
``block_pos``, ``block_quat`` ``(qx, qy, qz, qw)``, ``tilt``, ``slip``.

- **Held values.** When the tags are not seen in the latest frame (occluded, blurred), the last
  visible estimate is kept (zero-order hold) and ``visible`` is False; ``age`` keeps growing from
  that estimate's capture. The sim must model the same: values held at the camera rate, 1-3
  policy steps old, with dropouts. The env aborts when ``age`` exceeds
  ``SafetyLimits.max_block_age`` for a task that observes the block.
- **Slip reference.** The sim's slip is the pivot edge's y minus its value at the start
  (``PivotConfig.pivot_y``, where the block was placed). Here: the edge's y measured at reset
  (`set_reference`, done by `FR3Env.reset`), or a fixed ``pivot_y``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class BlockObservation:
    """The block at one env tick [m, rad, s].

    Attributes:
        visible: the block was found in the latest processed frame.
        block_pos: `(3,)` block centre in the base frame (last visible estimate).
        block_quat: `(4,)` ``(qx, qy, qz, qw)``, ``qw >= 0``.
        tilt: rotation about x moving the top toward +y.
        slip: pivot edge y minus the reference (NaN without a reference).
        edge_y: pivot edge y in the base frame.
        stamp: capture time of the held estimate (camera source clock).
        age: capture of the held estimate → this tick [s].
        latency: capture → result of the held estimate [s].
        seq: frame number of the held estimate.
        n_tags: tags used in it.
        error_px: its reprojection error.
        frames_since_visible: processed frames without the block since the held estimate.
    """

    visible: bool
    block_pos: NDArray
    block_quat: NDArray
    tilt: float
    slip: float
    edge_y: float
    stamp: float
    age: float
    latency: float
    seq: int
    n_tags: int
    error_px: float
    frames_since_visible: int = 0

    @property
    def R(self) -> NDArray:
        """`(3, 3)` block orientation in the base frame (columns: block axes)."""
        return Rotation.from_quat(self.block_quat).as_matrix()

    def obs(self) -> dict[str, NDArray | float]:
        """The terms in contact_lab's ``observe()`` names."""
        return {"block_pos": self.block_pos, "block_quat": self.block_quat, "tilt": self.tilt, "slip": self.slip}

    def log_values(self) -> dict[str, NDArray | float]:
        return {
            **self.obs(),
            "block_visible": float(self.visible),
            "block_age": self.age,
            "block_latency": self.latency,
            "block_stamp": self.stamp,
            "block_seq": float(self.seq),
            "block_n_tags": float(self.n_tags),
            "block_error_px": self.error_px,
            "edge_y": self.edge_y,
        }


def missing_log_values() -> dict[str, NDArray | float]:
    """`BlockObservation.log_values` keys, all NaN: the block not seen yet (same stream layout)."""
    nan = float("nan")
    return {
        "block_pos": np.full(3, nan),
        "block_quat": np.full(4, nan),
        "tilt": nan,
        "slip": nan,
        "block_visible": 0.0,
        "block_age": nan,
        "block_latency": nan,
        "block_stamp": nan,
        "block_seq": nan,
        "block_n_tags": 0.0,
        "block_error_px": nan,
        "edge_y": nan,
    }


class BlockReader:
    """The camera's latest block estimate at each tick, held through dropouts.

    Args:
        camera: an ``arm_client.perception.Camera`` with a ``BlockTracker`` detector (see module).
        pivot_y: fixed slip reference [m]; None: set at each reset from the measured edge.
        now: ``time.monotonic``-like clock (the frames' ``received`` clock).
    """

    def __init__(self, camera, pivot_y: float | None = None, now: Callable[[], float] = time.monotonic):
        self.camera = camera
        self.fixed_pivot_y = pivot_y
        self.reference: float | None = pivot_y
        self._now = now
        self._held = None  # last sample with a visible block
        self._last_seq = None
        self._misses = 0

    def set_reference(self, edge_y: float | None = None) -> float:
        """Slip reference: `edge_y`, else the fixed ``pivot_y``, else the held estimate's edge."""
        if edge_y is None:
            if self.fixed_pivot_y is not None:
                edge_y = self.fixed_pivot_y
            elif self._held is not None:
                edge_y = float(self._held.result.edge_y)
            else:
                raise RuntimeError("no visible block yet to take the slip reference from")
        self.reference = float(edge_y)
        return self.reference

    def _update(self) -> None:
        sample = self.camera.latest()
        if sample is None or sample.frame.seq == self._last_seq:
            return
        self._last_seq = sample.frame.seq
        if sample.result is not None and sample.result.visible:
            self._held, self._misses = sample, 0
        else:
            self._misses += 1

    def read(self, now: float | None = None) -> BlockObservation | None:
        """The block now; None until the block has been seen once."""
        self._update()
        held = self._held
        if held is None:
            return None
        now = self._now() if now is None else now
        est, frame = held.result, held.frame
        transport = frame.latency if np.isfinite(frame.latency) else 0.0
        slip = float(est.edge_y) - self.reference if self.reference is not None else float("nan")
        return BlockObservation(
            visible=self._misses == 0,
            block_pos=np.asarray(est.position, dtype=float).copy(),
            block_quat=np.asarray(est.quat, dtype=float).copy(),
            tilt=float(est.tilt),
            slip=slip,
            edge_y=float(est.edge_y),
            stamp=float(frame.stamp),
            age=now - frame.received + transport,
            latency=float(held.latency),
            seq=int(frame.seq),
            n_tags=len(est.tag_ids),
            error_px=float(est.error),
            frames_since_visible=self._misses,
        )

    def wait_visible(self, timeout: float = 2.0, sleep: Callable[[float], None] = time.sleep) -> BlockObservation:
        """Wait until the latest processed frame shows the block."""
        deadline = self._now() + timeout
        while True:
            block = self.read()
            if block is not None and block.visible:
                return block
            if self._now() > deadline:
                raise TimeoutError(f"block not seen by the camera within {timeout:.1f} s (tags in view? camera running?)")
            sleep(0.01)
