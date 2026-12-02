"""Robot (SAPIEN mesh) layer for calibrated-camera renders.

gsplat renders the Gaussian layers (object, background) only; the robot is a SAPIEN mesh
articulation. For a calibrated camera that exists in the env as a ManiSkill sensor camera
(same name, exact K and pose, see ``sim.env._default_sensor_configs``), the robot is
rendered by SAPIEN and merged per pixel by depth: a robot pixel wins where it is nearer than
the Gaussians (or where there is no Gaussian). Only robot links are taken from the SAPIEN
image (per-link segmentation), so the twin's hidden collision proxies never leak in.
"""
from __future__ import annotations

import dataclasses

import numpy as np

ROBOT_LABEL = "robot"


def robot_layer(env, camera_name: str) -> dict:
    """SAPIEN render of the robot from sensor camera ``camera_name``: rgb [H,W,3] 0..1, depth [H,W] m, mask."""
    import torch

    e = env.unwrapped
    if e.agent is None:
        raise ValueError("environment has no robot")
    sensors = e.scene.sensors
    if camera_name not in sensors:
        raise KeyError(f"no sensor camera {camera_name!r} in the env (have {sorted(sensors)})")
    e.scene.update_render(update_sensors=True, update_human_render_cameras=False)
    cam = sensors[camera_name]
    cam.capture()
    obs = cam.get_obs(rgb=True, depth=True, position=False, segmentation=True)
    ids = torch.cat([link.per_scene_id.reshape(-1) for link in e.agent.robot.links]).to(obs["segmentation"].device)
    seg = obs["segmentation"][0, ..., 0]
    mask = torch.isin(seg.to(ids.dtype), ids)
    rgb = obs["rgb"][0, ..., :3].float() / 255.0
    depth = obs["depth"][0, ..., 0].float() / 1000.0  # ManiSkill depth: int16 millimetres
    mask &= depth > 0
    return {"rgb": rgb, "depth": depth, "mask": mask}


def composite_robot(result, layer):
    """New RenderResult: Gaussian render + robot layer, depth-tested per pixel."""
    import torch

    dev = result.rgb.device
    rgb_r, d_r = layer["rgb"].to(dev), layer["depth"].to(dev)
    m = layer["mask"].to(dev)
    if tuple(m.shape) != tuple(result.depth.shape):
        raise ValueError(f"robot layer {tuple(m.shape)} != render {tuple(result.depth.shape)}")
    d_g = torch.nan_to_num(result.depth, nan=float("inf"))
    win = m & (d_r < d_g)
    rgb = torch.where(win[..., None], rgb_r, result.rgb)
    alpha = torch.where(win, torch.ones_like(result.alpha), result.alpha)
    depth = torch.where(win, d_r, result.depth)
    valid = result.valid | win
    names = tuple(result.link_names) + (ROBOT_LABEL,)
    link_id = result.link_id
    if link_id is not None:
        link_id = torch.where(win, torch.full_like(link_id, len(result.link_names)), link_id)
    return dataclasses.replace(result, rgb=rgb, alpha=alpha, depth=depth, valid=valid, link_id=link_id,
                               link_names=names)


# ----------------------------------------------------------------------------- batched (RL)


class BatchedRobotLayer:
    """SAPIEN render of the robot in all B sub-scenes from one sensor camera, per-env link ids.

    The mask of env b uses env b's own robot link ids (``Link.per_scene_id``; no flattening across envs, no
    ``[0]`` indexing). Links in ``exclude_links`` (debug markers such as the red TCP sphere) are not robot
    pixels. The fridge links carry no render shapes in the twin env, so the SAPIEN image holds only the robot.
    """

    def __init__(self, env, camera_uid: str, exclude_links=("tcp",)):
        import torch

        e = env.unwrapped
        if e.agent is None:
            raise ValueError("environment has no robot")
        if camera_uid not in e.scene.sensors:
            raise KeyError(f"no sensor camera {camera_uid!r} (have {sorted(e.scene.sensors)})")
        self.env, self.uid = e, camera_uid
        links = [l for l in e.agent.robot.links if l.name not in set(exclude_links)]
        ids = torch.stack([torch.as_tensor(l.per_scene_id, device=e.device).reshape(-1) for l in links], -1)  # [B,L]
        if ids.shape[0] != e.num_envs:
            raise ValueError(f"per-scene link ids {tuple(ids.shape)} for {e.num_envs} envs")
        self.ids = ids
        self.link_names = [l.name for l in links]

    def capture(self, update_render: bool = True) -> dict:
        """rgb [B,H,W,3] uint8, depth [B,H,W] float m (0 = no hit), mask [B,H,W] bool.

        ``update_render=False`` reuses the scene render state of a capture made earlier in the same step
        (several policy views of one simulation state).
        """
        import torch

        e = self.env
        if update_render:
            e.scene.update_render(update_sensors=True, update_human_render_cameras=False)
        cam = e.scene.sensors[self.uid]
        cam.capture()
        obs = cam.get_obs(rgb=True, depth=True, position=False, segmentation=True)
        seg = obs["segmentation"][..., 0].to(self.ids.dtype)
        mask = (seg[..., None] == self.ids[:, None, None, :]).any(-1)
        depth = obs["depth"][..., 0].float() / 1000.0  # ManiSkill depth: int16 millimetres
        mask &= depth > 0
        return {"rgb": obs["rgb"][..., :3], "depth": depth, "mask": mask}


def composite_batched(gs: dict, robot: dict):
    """uint8 RGB [B,H,W,3]: robot pixel where it is nearer than the Gaussians' expected depth (or none there).

    Hard per-pixel depth test on expected depth (same approximation as ``composite_robot``; semi-transparent
    splat edges in front of the robot are not blended). Invalid Gaussian depth (NaN) counts as infinitely far.
    """
    import torch

    d_g = torch.nan_to_num(gs["depth"], nan=float("inf"))
    win = robot["mask"] & (robot["depth"] < d_g)
    g8 = (gs["rgb"] * 255.0).round().clamp(0, 255).to(torch.uint8)
    return torch.where(win[..., None], robot["rgb"], g8), win
