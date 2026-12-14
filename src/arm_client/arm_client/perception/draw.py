"""Overlays for the preview: tag outlines, the block's box and axes, its tilt."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from .frames import Intrinsics
from .tags import project


def draw_detections(image: NDArray, detections, color=(0, 200, 255)) -> NDArray:
    for d in detections:
        pts = np.round(d.corners).astype(np.int32)
        cv2.polylines(image, [pts], True, color, 2)
        cv2.circle(image, tuple(pts[0]), 4, (0, 0, 255), -1)  # top-left corner
        cv2.putText(image, str(d.id), tuple(np.round(d.center).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return image


def draw_block(image: NDArray, estimate, intrinsics: Intrinsics, half_extents: NDArray) -> NDArray:
    """The block's box (green), its axes (x red, y green, z blue) and pose text, if visible."""
    if estimate is None:
        return image
    draw_detections(image, getattr(estimate, "detections", ()))
    if not estimate.visible:
        cv2.putText(image, f"block: {estimate.reason}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return image
    hx, hy, hz = half_extents
    box = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    px = np.round(project(estimate.T_cam_block, box, intrinsics)).astype(int)
    for i in range(8):
        for j in range(i + 1, 8):
            if bin(i ^ j).count("1") == 1:  # box edges differ in one coordinate
                cv2.line(image, tuple(px[i]), tuple(px[j]), (0, 220, 0), 1)
    axes = project(estimate.T_cam_block, np.array([[0, 0, 0], [hx, 0, 0], [0, hy, 0], [0, 0, hz]]), intrinsics)
    axes = np.round(axes).astype(int)
    for k, color in zip(range(1, 4), [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
        cv2.line(image, tuple(axes[0]), tuple(axes[k]), color, 2)
    p = estimate.position
    text = (f"block [{p[0]:.3f} {p[1]:.3f} {p[2]:.3f}] m  tilt {np.rad2deg(estimate.tilt):.1f} deg  "
            f"edge_y {estimate.edge_y:.3f}  tags {list(estimate.tag_ids)}  {estimate.error:.2f} px")
    cv2.putText(image, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    return image
