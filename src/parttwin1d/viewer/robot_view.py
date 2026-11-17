"""Robot visual meshes in the viser scene, posed from live PhysX link poses.

The browser GUI renders the object with gsplat on the server; the robot has no
Gaussians, so its URDF visual meshes are drawn by viser itself and placed every
snapshot at ``snapshot.T_world_robot_link`` (from SAPIEN, not FK). viser
depth-tests scene meshes against the gsplat depth sent with the background, so
robot and splats occlude each other correctly.

Verified for the Panda: the ``.glb`` visual meshes are stored in the URDF link
frame (bounds identical to the collision STLs), so they are placed with the
URDF ``<visual><origin>`` only — no glTF axis conversion.
"""
from __future__ import annotations

import numpy as np

from ..assets.urdf import parse_urdf
from ..geometry.se3 import quat_from_matrix


class RobotMeshes:
    def __init__(self, server, urdf_path, link_names, *, root: str = "/robot"):
        self.server = server
        self.model = parse_urdf(urdf_path)
        self.nodes: dict[str, object] = {}
        self.skipped: list[str] = []
        sc = server.scene
        for link in link_names:
            ul = self.model.links.get(link)
            if ul is None or not ul.visuals:
                continue
            node = sc.add_frame(f"{root}/{link}", show_axes=False)
            self.nodes[link] = node
            for i, v in enumerate(ul.visuals):
                T = v.T_link_visual
                kw = dict(wxyz=quat_from_matrix(T[:3, :3]), position=T[:3, 3])
                scale = v.scale if len(set(v.scale)) > 1 else v.scale[0]
                name = f"{root}/{link}/visual{i}"
                if v.filename.suffix.lower() == ".glb":
                    sc.add_glb(name, v.filename.read_bytes(), scale=scale, **kw)
                else:  # obj / stl / dae via trimesh
                    try:
                        import trimesh

                        mesh = trimesh.load(str(v.filename), force="mesh")
                        sc.add_mesh_trimesh(name, mesh, scale=scale, **kw)
                    except Exception as exc:  # pragma: no cover - asset dependent
                        self.skipped.append(f"{link}:{v.filename.name} ({exc})")

    def update(self, snapshot) -> None:
        if not snapshot.T_world_robot_link:
            return
        with self.server.atomic():
            for link, node in self.nodes.items():
                T = snapshot.T_world_robot_link.get(link)
                if T is None:
                    continue
                node.position = T[:3, 3]
                node.wxyz = quat_from_matrix(T[:3, :3])

    def set_visible(self, visible: bool) -> None:
        for node in self.nodes.values():
            node.visible = bool(visible)

    def bounds(self, snapshot) -> tuple[np.ndarray, np.ndarray] | None:
        pts = [T[:3, 3] for T in snapshot.T_world_robot_link.values()]
        return (np.min(pts, 0), np.max(pts, 0)) if pts else None
