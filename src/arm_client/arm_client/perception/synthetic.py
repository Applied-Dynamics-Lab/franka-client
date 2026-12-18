"""Synthetic camera images of tags at known poses: ground truth for tests, and a detector demo without a camera.

    image = render_scene(intrinsics, T_cam_world, [PlacedTag("tag36h11", 0, 0.03, T_world_tag)])

Pinhole projection without distortion; each printed tag (black square + white margin) is a
textured plane warped into the image over a grey background.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from .frames import Frame, Intrinsics
from .geometry import invert, transform_points
from .tags import render_tag


@dataclass(frozen=True)
class PlacedTag:
    """A printed tag: family, id, black-square edge [m], and its pose (tag frame) in the world."""

    family: str
    id: int
    size: float
    T_world_tag: NDArray


def render_scene(
    intrinsics: Intrinsics,
    T_cam_world: NDArray,
    tags: list[PlacedTag],
    background: int = 110,
    noise: float = 0.0,
    blur: float = 0.0,
    rng: np.random.Generator | None = None,
    supersample: int = 2,
) -> NDArray:
    """BGR uint8 image of `tags` seen by a camera at `T_cam_world` (world → optical frame)."""
    w, h = intrinsics.width, intrinsics.height
    ss = max(1, int(supersample))
    K = intrinsics.K.copy()
    K[:2] *= ss
    K[0, 2] += 0.5 * (ss - 1)  # pixel centres of the supersampled grid
    K[1, 2] += 0.5 * (ss - 1)
    canvas = np.full((h * ss, w * ss), background, np.float32)
    for tag in tags:
        marker_px = 240  # the black square, without the white margin
        texture = render_tag(tag.family, tag.id, pixels=marker_px)
        cells = texture.shape[0]
        half = 0.5 * tag.size * cells / marker_px
        corners = np.array([[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]])
        cam = transform_points(T_cam_world @ tag.T_world_tag, corners)
        if np.any(cam[:, 2] <= 1e-3):
            continue  # behind the camera
        px = (cam @ K.T)[:, :2] / cam[:, 2:3]
        # texture corners at pixel edges (OpenCV puts pixel centres on integers)
        src = np.array([[0, 0], [cells, 0], [cells, cells], [0, cells]], np.float32) - 0.5
        H = cv2.getPerspectiveTransform(src, px.astype(np.float32))
        warped = cv2.warpPerspective(texture.astype(np.float32), H, (w * ss, h * ss), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.ones_like(texture, np.float32), H, (w * ss, h * ss), flags=cv2.INTER_LINEAR)
        canvas = canvas * (1.0 - mask) + warped
    image = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA) if ss > 1 else canvas
    if blur > 0:
        image = cv2.GaussianBlur(image, (0, 0), blur)
    if noise > 0:
        rng = rng or np.random.default_rng()
        image = image + rng.normal(0.0, noise, image.shape)
    gray = np.clip(image, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def synthetic_frame(
    intrinsics: Intrinsics, T_base_cam: NDArray, tags: list[PlacedTag], seq: int = 0, **render_kwargs
) -> Frame:
    """A `Frame` of `tags` (poses in the base frame) seen from `T_base_cam`."""
    image = render_scene(intrinsics, invert(T_base_cam), tags, **render_kwargs)
    return Frame(image, intrinsics, stamp=time.time(), received=time.monotonic(), seq=seq, latency=0.0)


def block_tags(config, T_base_block: NDArray) -> list[PlacedTag]:
    """The tags of a `BlockTrackerConfig` with the block at `T_base_block`."""
    return [PlacedTag(config.tag_family, t.id, config.tag_size, T_base_block @ t.T_block_tag) for t in config.tags]
