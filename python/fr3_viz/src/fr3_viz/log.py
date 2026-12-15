"""Small helpers over the Rerun SDK: scalar series, moving points, events, all on the ``time`` timeline [s]."""

from __future__ import annotations

import numpy as np
import rerun as rr

# colours (RGB): what the robot was asked, what it did, the simulation, warnings
TARGET = (230, 75, 60)
ROBOT = (40, 170, 90)
SIM = (60, 120, 230)
NEUTRAL = (150, 150, 150)
AXIS = {"x": (230, 75, 60), "y": (40, 170, 90), "z": (60, 120, 230)}
JOINTS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75), (227, 119, 194)]


def series(entity: str, t: np.ndarray, values: np.ndarray, name: str | None = None, color=None, width: float = 1.5) -> None:
    """A scalar time series (NaN samples dropped)."""
    t = np.asarray(t, dtype=float)
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(t) & np.isfinite(v)
    if not ok.any():
        return
    rr.log(entity, rr.SeriesLines(names=name or entity.rsplit("/", 1)[-1], colors=color, widths=width), static=True)
    rr.send_columns(entity, indexes=[rr.TimeColumn("time", duration=t[ok])], columns=rr.Scalars.columns(scalars=v[ok]))


def moving_point(entity: str, t: np.ndarray, positions: np.ndarray, color, radius: float) -> None:
    """A 3D point that moves with time."""
    ok = np.all(np.isfinite(positions), axis=1) & np.isfinite(t)
    if not ok.any():
        return
    rr.log(entity, rr.Points3D.from_fields(colors=[color], radii=[radius]), static=True)
    rr.send_columns(
        entity,
        indexes=[rr.TimeColumn("time", duration=t[ok])],
        columns=rr.Points3D.columns(positions=positions[ok]).partition(np.ones(int(ok.sum()), dtype=int)),
    )


def path(entity: str, positions: np.ndarray, color, radius: float = 0.0008) -> None:
    """The whole path as a static line."""
    p = positions[np.all(np.isfinite(positions), axis=1)]
    if len(p) > 1:
        rr.log(entity, rr.LineStrips3D([p], colors=[color], radii=[radius]), static=True)


def event(entity: str, t: float, text: str, level: str = "INFO") -> None:
    rr.set_time("time", duration=t)
    rr.log(entity, rr.TextLog(text, level=level))


def markdown(entity: str, text: str) -> None:
    rr.log(entity, rr.TextDocument(text, media_type=rr.MediaType.MARKDOWN), static=True)


def view_3d(look_at=None, name: str = "3D", origin: str = "world"):
    """The 3D view, looking at `look_at` (default: in front of the robot) from the front right, above."""
    import rerun.blueprint as rrb

    target = np.asarray(look_at if look_at is not None else (0.4, 0.0, 0.3), dtype=float)
    eye = rrb.EyeControls3D(kind=rrb.Eye3DKind.Orbital, look_target=target, position=target + np.array([0.85, -0.8, 0.45]), eye_up=(0.0, 0.0, 1.0))
    return rrb.Spatial3DView(name=name, origin=origin, eye_controls=eye)


def time_panel():
    import rerun.blueprint as rrb

    return rrb.TimePanel(state="collapsed", timeline="time", playback_speed=1.0)
