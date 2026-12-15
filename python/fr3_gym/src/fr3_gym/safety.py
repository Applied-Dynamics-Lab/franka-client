"""Client-side checks that end an episode.

The server keeps its own limits (``osc_controller``: contact force limiter, torque saturation and
rate limit, error clamps, collision reflex); these checks stop the client from commanding
anything once something looks wrong, and say why.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .state import ROBOT_MODE_NAMES, Snapshot


@dataclass(frozen=True)
class SafetyLimits:
    """[m, N, s].

    Args:
        workspace_low, workspace_high: box (base frame) the fingertip target must stay in.
        max_force: external force norm that ends the episode. Keep it at or below the server's
            ``contact_limit.max_force``.
        max_target_lead: largest distance between the fingertip target and the fingertip.
        max_state_age: oldest robot state accepted at a tick.
        max_lateness: largest loop lateness accepted, in periods.
        max_feedforward_force: cap on the feedforward force norm sent (the force is scaled down
            to it, not refused). The pivot policy's largest is 10 N x sqrt(3) = 17.3 N.
        max_block_age: oldest block estimate (capture → tick) accepted when the policy observes
            the block. 30 Hz camera: ~40-70 ms normally (frame period + latency), so 0.15 s
            allows about two lost frames. Tune at stage 0b, matched to the dropouts in sim.
    """

    workspace_low: tuple[float, float, float] = (0.25, -0.35, 0.02)
    workspace_high: tuple[float, float, float] = (0.70, 0.35, 0.70)
    max_force: float = 25.0
    max_target_lead: float = 0.05
    max_state_age: float = 0.02
    max_lateness: float = 2.0
    max_block_age: float = 0.15
    max_feedforward_force: float = 17.4


class SafetyMonitor:
    """Each check returns None when fine, otherwise the reason to stop."""

    def __init__(self, limits: SafetyLimits | None = None) -> None:
        self.limits = limits or SafetyLimits()

    def check_target(self, target, fingertip=None) -> str | None:
        """`fingertip` None skips the lead check (shadow mode: the arm does not follow the target)."""
        target = np.asarray(target, dtype=float)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            return f"invalid target {target}"
        low, high = np.asarray(self.limits.workspace_low), np.asarray(self.limits.workspace_high)
        if np.any(target < low) or np.any(target > high):
            return f"target {np.round(target, 3)} outside the workspace box {low}..{high}"
        if fingertip is None:
            return None
        lead = float(np.linalg.norm(target - np.asarray(fingertip)))
        if lead > self.limits.max_target_lead:
            return f"target {lead * 1e3:.0f} mm from the fingertip (max {self.limits.max_target_lead * 1e3:.0f} mm)"
        return None

    def cap_force(self, force) -> NDArray:
        """`force` scaled down to ``max_feedforward_force``; a non-finite force becomes zero."""
        force = np.asarray(force, dtype=float)
        if force.shape != (3,) or not np.all(np.isfinite(force)):
            return np.zeros(3)
        norm = float(np.linalg.norm(force))
        cap = self.limits.max_feedforward_force
        return force * (cap / norm) if norm > cap else force

    def check_state(self, snapshot: Snapshot, now: float, check_force: bool = True) -> str | None:
        """Robot fault, stale state, external force (unless `check_force` is False), non-finite joints."""
        if snapshot.faulted:
            return f"robot mode {ROBOT_MODE_NAMES.get(snapshot.robot_mode, snapshot.robot_mode)}"
        age = now - snapshot.received
        if age > self.limits.max_state_age:
            return f"robot state {age * 1e3:.0f} ms old (max {self.limits.max_state_age * 1e3:.0f} ms)"
        if check_force and snapshot.force_norm > self.limits.max_force:
            return f"external force {snapshot.force_norm:.1f} N (max {self.limits.max_force:.0f} N)"
        if not (np.all(np.isfinite(snapshot.q)) and np.all(np.isfinite(snapshot.dq))):
            return "non-finite joint state"
        return None

    def check_block(self, block) -> str | None:
        """`block`: a `BlockObservation` or None (never seen)."""
        if block is None:
            return "block not seen by the camera"
        if block.age > self.limits.max_block_age:
            return f"block estimate {block.age * 1e3:.0f} ms old (max {self.limits.max_block_age * 1e3:.0f} ms, {block.frames_since_visible} frames without it)"
        if not (np.all(np.isfinite(block.block_pos)) and np.isfinite(block.tilt)):
            return "non-finite block estimate"
        return None

    def check_timing(self, lateness: float, period: float) -> str | None:
        if lateness > self.limits.max_lateness * period:
            return f"loop {lateness * 1e3:.1f} ms late (max {self.limits.max_lateness:.0f} periods)"
        return None
