"""Camera calibration: the calibration branch of the detector pipeline.

- `CharucoStage` (``board`` feature): ChArUco corners, their board coordinates and the board pose.
- `IntrinsicCalibration`: collects distinct board views, solves K and distortion (``cv2.calibrateCamera``).
- `HandEyeCalibration`: hand poses + board poses → `T_base_cam` (eye-to-hand, ``cv2.calibrateHandEye``).
- `CameraCalibration`: the result, ``configs/perception/calibration.yaml``.

Solving is not per-frame work: the ``fr3 calibrate`` commands feed views and solve on demand.
"""

from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray

from .frames import Frame

logger = logging.getLogger(__name__)


def default_calibration_path() -> Path:
    from arm_client import CONFIG_DIR

    return CONFIG_DIR / "perception" / "calibration.yaml"


@dataclass
class CameraCalibration:
    """Calibrated intrinsics (for one image size) and the camera pose in the robot base frame.

    Attributes:
        width, height: image size the intrinsics are for [px].
        K: `(3, 3)` camera matrix; dist: OpenCV distortion coefficients; rms: reprojection error [px].
        T_base_cam: `(4, 4)` camera optical frame in the robot base frame.
        hand_eye_residual: ``{"position_mm", "rotation_deg"}`` spread of the hand-eye solution.
        serial: camera serial number; date: when last saved (ISO).
    """

    width: int | None = None
    height: int | None = None
    K: NDArray | None = None
    dist: NDArray | None = None
    rms: float | None = None
    T_base_cam: NDArray | None = None
    hand_eye_residual: dict | None = None
    serial: str | None = None
    date: str | None = None

    @property
    def has_intrinsics(self) -> bool:
        return self.K is not None and self.width is not None and self.height is not None

    @property
    def has_extrinsics(self) -> bool:
        return self.T_base_cam is not None

    def matches(self, intrinsics) -> bool:
        """Whether the calibrated intrinsics are for this image size."""
        return self.has_intrinsics and (self.width, self.height) == (intrinsics.width, intrinsics.height)

    @classmethod
    def load(cls, path: str | Path | None = None) -> CameraCalibration:
        path = Path(path) if path is not None else default_calibration_path()
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown calibration keys in {path}: {sorted(unknown)}")
        for key in ("K", "dist", "T_base_cam"):
            if data.get(key) is not None:
                data[key] = np.asarray(data[key], dtype=float)
        if data.get("serial") is not None:
            data["serial"] = str(data["serial"])
        return cls(**data)

    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path) if path is not None else default_calibration_path()
        self.date = datetime.datetime.now().isoformat(timespec="seconds")
        data = {}
        for f in fields(self):
            value = getattr(self, f.name)
            data[f.name] = value.tolist() if isinstance(value, np.ndarray) else value
        with open(path, "w") as out:
            out.write("# Camera calibration, written by `fr3 calibrate`; do not edit by hand.\n")
            yaml.safe_dump(data, out, sort_keys=False, default_flow_style=None)
        return path


@dataclass(frozen=True)
class BoardView:
    """ChArUco corners found in one frame.

    Attributes:
        corners: `(N, 2)` image points [px]; ids: `(N,)` corner ids; object_points: `(N, 3)` [m] in
        the board frame (x right, y down along the printed board, z into it).
        image_size: ``(width, height)``.
        T_cam_board: `(4, 4)` board pose in the camera frame, or None.
    """

    corners: NDArray
    ids: NDArray
    object_points: NDArray
    image_size: tuple[int, int]
    T_cam_board: NDArray | None = field(default=None)


_SUBPIX = (3, 50, 0.001)  # cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50 iterations, 0.001 px


class CharucoStage:
    """Pipeline stage: a ChArUco board in the frame → `BoardView` (None below `min_corners`).

    Args:
        squares: ``(columns, rows)`` of the chessboard.
        square_size, marker_size: edges [m], measured on the print; ``marker_size < square_size``.
        dictionary: ArUco dictionary of the board markers (not the tracking tags' family).
        calibration: `CameraCalibration` whose K/dist are used for the board pose when its image
            size matches the frame; else the frame's intrinsics.
        min_corners: fewer corners than this → None.
    """

    requires = None
    provides = "board"

    def __init__(self, squares=(7, 5), square_size: float | None = None, marker_size: float | None = None,
                 dictionary: str = "DICT_5X5_100", calibration: CameraCalibration | None = None,
                 min_corners: int = 6):
        import cv2

        if square_size is None or marker_size is None:
            raise ValueError("charuco: square_size and marker_size [m] are required (measure the print)")
        if not 0 < marker_size < square_size:
            raise ValueError(f"charuco: need 0 < marker_size < square_size, got {marker_size}, {square_size}")
        if not hasattr(cv2.aruco, dictionary):
            raise ValueError(f"charuco: unknown dictionary {dictionary!r}")
        self.board = cv2.aruco.CharucoBoard(
            tuple(int(n) for n in squares), float(square_size), float(marker_size),
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)),
        )
        self._detector = cv2.aruco.CharucoDetector(self.board)
        self.calibration = calibration
        self.min_corners = min_corners

    def board_image(self, px_per_square: int = 160) -> NDArray:
        """The board as a mono image, `px_per_square` pixels per square (to print at the right scale)."""
        cols, rows = self.board.getChessboardSize()
        return self.board.generateImage((cols * px_per_square, rows * px_per_square), marginSize=0, borderBits=1)

    def __call__(self, frame: Frame, upstream=None) -> BoardView | None:
        import cv2

        gray = frame.gray()
        corners, ids, _, _ = self._detector.detectBoard(gray)
        if ids is None or len(ids) < self.min_corners:
            return None
        # detectBoard's corners sit ~0.5 px off along +x and +y (OpenCV 4.13, measured on rendered
        # boards at 0/90/180 deg); a plain cornerSubPix from there lands within 0.1 px
        corners = cv2.cornerSubPix(gray, corners.astype(np.float32), (5, 5), (-1, -1), _SUBPIX)
        obj, img = self.board.matchImagePoints(corners, ids)
        obj, img = obj.reshape(-1, 3), img.reshape(-1, 2)
        if self.calibration is not None and self.calibration.matches(frame.intrinsics):
            K, dist = self.calibration.K, self.calibration.dist
        else:
            K, dist = frame.intrinsics.K, frame.intrinsics.dist
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist if dist is not None and len(dist) else None)
        T = None
        if ok:
            T = np.eye(4)
            T[:3, :3] = cv2.Rodrigues(rvec)[0]
            T[:3, 3] = tvec.ravel()
        size = (frame.image.shape[1], frame.image.shape[0])
        return BoardView(corners=img, ids=ids.ravel().astype(int), object_points=obj, image_size=size, T_cam_board=T)


class IntrinsicCalibration:
    """Collects distinct board views; `solve()` gives K and distortion.

    A view is kept if it has at least `min_corners` corners and differs from every kept view: the
    corners both views share moved on average by at least `min_shift` × image width (position,
    scale and tilt all move them).
    """

    def __init__(self, min_views: int = 15, min_corners: int = 12, min_shift: float = 0.05):
        self.min_views = min_views
        self.min_corners = min_corners
        self.min_shift = min_shift
        self.views: list[BoardView] = []

    @property
    def n_views(self) -> int:
        return len(self.views)

    def _distinct(self, view: BoardView) -> bool:
        limit = self.min_shift * view.image_size[0]
        for kept in self.views:
            common, a, b = np.intersect1d(view.ids, kept.ids, return_indices=True)
            if len(common) >= 4 and np.linalg.norm(view.corners[a] - kept.corners[b], axis=1).mean() < limit:
                return False
        return True

    def add(self, view: BoardView | None) -> bool:
        """Keep `view` if it has enough corners and is not a near-duplicate; returns whether it was kept."""
        if view is None or len(view.ids) < self.min_corners or not self._distinct(view):
            return False
        if self.views and view.image_size != self.views[0].image_size:
            raise ValueError(f"view size {view.image_size} differs from {self.views[0].image_size}")
        self.views.append(view)
        return True

    def solve(self, fix_k3: bool = True, flags: int = 0) -> CameraCalibration:
        """K and distortion. `fix_k3` holds k3 at 0: a free k3 over-fits a low-distortion lens
        (a real D435 run gave k2 = 1.2, k3 = -4.2: ~37 px off at the image corners)."""
        import cv2

        if fix_k3:
            flags |= cv2.CALIB_FIX_K3
        if self.n_views < self.min_views:
            raise ValueError(f"need more distinct board views: {self.n_views} of {self.min_views}")
        obj = [v.object_points.astype(np.float32) for v in self.views]
        img = [v.corners.astype(np.float32).reshape(-1, 1, 2) for v in self.views]
        size = self.views[0].image_size
        rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None, flags=flags)
        return CameraCalibration(width=size[0], height=size[1], K=K, dist=dist.ravel(), rms=float(rms))


class HandEyeCalibration:
    """Eye-to-hand: camera fixed, board fixed on the hand → `T_base_cam`.

    `add` pairs a hand pose (`T_base_ee`, from the robot) with the board pose seen at that moment
    (`T_cam_board`). OpenCV's solver is eye-in-hand; fed with the inverted hand poses (`T_ee_base`)
    it returns the camera in the base frame.
    """

    def __init__(self, min_poses: int = 10, min_rotation_deg: float = 5.0):
        self.min_poses = min_poses
        self.min_rotation_deg = min_rotation_deg
        self.T_base_ee: list[NDArray] = []
        self.T_cam_board: list[NDArray] = []

    @property
    def n_poses(self) -> int:
        return len(self.T_base_ee)

    def add(self, T_base_ee: NDArray, T_cam_board: NDArray) -> None:
        self.T_base_ee.append(np.asarray(T_base_ee, float))
        self.T_cam_board.append(np.asarray(T_cam_board, float))

    def _rotation_spread(self) -> NDArray:
        """RMS spread [deg] of the hand rotations (relative to the first) along their principal axes."""
        import cv2

        R0 = self.T_base_ee[0][:3, :3]
        vecs = [cv2.Rodrigues(R0.T @ T[:3, :3])[0].ravel() for T in self.T_base_ee[1:]]
        return np.rad2deg(np.linalg.svd(np.array(vecs), compute_uv=False) / np.sqrt(len(vecs)))

    def solve(self, method: int | None = None) -> tuple[NDArray, dict]:
        import cv2

        if self.n_poses < self.min_poses:
            raise ValueError(f"need more hand poses: {self.n_poses} of {self.min_poses}")
        spread = self._rotation_spread()
        if np.sum(spread >= self.min_rotation_deg) < 2:
            raise ValueError(
                f"hand rotation too small or about one axis only (spread {np.round(spread, 1)} deg): "
                f"tilt the hand about at least two axes (RMS spread >= {self.min_rotation_deg:.0f} deg each)"
            )
        T_ee_base = [np.linalg.inv(T) for T in self.T_base_ee]
        R, t = cv2.calibrateHandEye(
            [T[:3, :3] for T in T_ee_base], [T[:3, 3] for T in T_ee_base],
            [T[:3, :3] for T in self.T_cam_board], [T[:3, 3] for T in self.T_cam_board],
            method=cv2.CALIB_HAND_EYE_DANIILIDIS if method is None else method,
        )
        T_base_cam = np.eye(4)
        T_base_cam[:3, :3], T_base_cam[:3, 3] = R, t.ravel()
        # the board is fixed on the hand: T_ee_board must come out the same from every pose
        T_ee_board = [np.linalg.inv(Tb) @ T_base_cam @ Tc for Tb, Tc in zip(self.T_base_ee, self.T_cam_board)]
        p = np.array([T[:3, 3] for T in T_ee_board])
        R_mean = T_ee_board[0][:3, :3]
        angles = [np.linalg.norm(cv2.Rodrigues(R_mean.T @ T[:3, :3])[0]) for T in T_ee_board]
        residual = {
            "position_mm": float(1e3 * np.linalg.norm(p - p.mean(0), axis=1).max()),
            "rotation_deg": float(np.rad2deg(np.max(angles))),
        }
        return T_base_cam, residual
