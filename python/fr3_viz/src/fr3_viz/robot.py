"""The FR3 in Rerun: meshes logged once, link poses from forward kinematics of the logged joints.

The model is franka-client's ``src/robot_arm/franka_rim/models/fr3_franka_hand.urdf`` (FR3 + Franka
hand, base frame = the robot's base frame). Forward kinematics with yourdfpy; each link's mesh is
static under ``world/robot/<link>`` and its pose a time series of ``Transform3D`` (``send_columns``).
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import rerun as rr

REPO = Path(__file__).resolve().parents[4]
URDF = REPO / "src" / "robot_arm" / "franka_rim" / "models" / "fr3_franka_hand.urdf"
ARM_JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]
LINK_COLOR = (225, 225, 230, 255)


def _rotation_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_quat()


@functools.lru_cache(maxsize=1)
def load_model(urdf: str = str(URDF)):
    import yourdfpy

    root = Path(urdf).parent

    def filename_handler(fname: str) -> str:
        return str(root / fname.split("models/", 1)[1]) if fname.startswith("package://") else fname

    return yourdfpy.URDF.load(urdf, filename_handler=filename_handler, load_meshes=True, build_scene_graph=True)


class RobotModel:
    """Meshes and forward kinematics of the FR3 + hand."""

    def __init__(self, urdf: Path = URDF):
        self.urdf = load_model(str(urdf))
        self.base = self.urdf.base_link
        self.links = [name for name in self.urdf.link_map if self._link_meshes(name)]

    def _link_meshes(self, link: str):
        """`(trimesh, T_link_mesh)` of the link's visuals."""
        scene = self.urdf.scene
        out = []
        for node in scene.graph.nodes_geometry:
            T, geom_name = scene.graph.get(node)
            parent = scene.graph.transforms.parents.get(node)
            if parent != link:
                continue
            T_link_node = scene.graph.get(frame_to=node, frame_from=link)[0]
            out.append((scene.geometry[geom_name], T_link_node))
        return out

    def log_static(self, prefix: str = "world/robot") -> None:
        for link in self.links:
            for k, (mesh, T) in enumerate(self._link_meshes(link)):
                m = mesh.copy()
                m.apply_transform(T)
                vertex_colors, albedo = None, LINK_COLOR
                try:
                    colors = np.asarray(m.visual.to_color().vertex_colors)
                    if colors.ndim == 1 and colors.size == 4:  # one material colour
                        albedo = tuple(int(c) for c in colors)
                    elif colors.ndim == 2 and len(colors) == len(m.vertices):
                        vertex_colors, albedo = colors, None
                except Exception:  # noqa: BLE001 - no material: default colour
                    pass
                rr.log(
                    f"{prefix}/{link}/mesh_{k}",
                    rr.Mesh3D(
                        vertex_positions=np.asarray(m.vertices, dtype=np.float32),
                        triangle_indices=np.asarray(m.faces, dtype=np.uint32),
                        vertex_normals=np.asarray(m.vertex_normals, dtype=np.float32),
                        vertex_colors=vertex_colors,
                        albedo_factor=albedo,
                    ),
                    static=True,
                )

    def link_poses(self, q: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """`{link: (translations (n, 3), quaternions xyzw (n, 4))}` in the base frame for `q` `(n, 7)`."""
        n = len(q)
        trans = {link: np.zeros((n, 3)) for link in self.links}
        quats = {link: np.zeros((n, 4)) for link in self.links}
        for i in range(n):
            cfg = dict(zip(ARM_JOINTS, q[i]))
            self.urdf.update_cfg(cfg)
            for link in self.links:
                T = self.urdf.get_transform(frame_to=link, frame_from=self.base)
                trans[link][i] = T[:3, 3]
                quats[link][i] = _rotation_to_quat_xyzw(T[:3, :3])
        return {link: (trans[link], quats[link]) for link in self.links}

    def log_trajectory(self, t: np.ndarray, q: np.ndarray, prefix: str = "world/robot", max_rate: float = 100.0) -> None:
        """Link poses over time on the ``time`` timeline, decimated to at most `max_rate` Hz."""
        ok = np.all(np.isfinite(q), axis=1)
        t, q = t[ok], q[ok]
        if len(t) == 0:
            return
        keep = _decimate(t, max_rate)
        t, q = t[keep], q[keep]
        for link, (p, quat) in self.link_poses(q).items():
            rr.send_columns(
                f"{prefix}/{link}",
                indexes=[rr.TimeColumn("time", duration=t)],
                columns=rr.Transform3D.columns(translation=p, quaternion=quat),
            )


def _decimate(t: np.ndarray, max_rate: float) -> np.ndarray:
    """Indices keeping at most one sample per 1/`max_rate` s."""
    keep, last = [], -np.inf
    for i, ti in enumerate(t):
        if ti - last >= 1.0 / max_rate - 1e-9:
            keep.append(i)
            last = ti
    return np.asarray(keep, dtype=int)
