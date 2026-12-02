"""Actor / critic observation contracts (fixed order, fixed normalization, saved with every export).

Actor (deployable; the same quantities exist on the real robot):
    rgb      [B, 84, 84, 9] uint8   three policy-rate RGB frames of the fixed ROI, OLDEST first
                                     (channels 0-2 = t-2, 3-5 = t-1, 6-8 = t); /255 once at network entry
             [B, 84, 84, 9V]        with V policy views (observation.extra_views): per frame the V views in
                                     order, channel = s*3V + v*3 + c
    proprio  [B, 22] float32         PROPRIO_FIELDS below, fixed affine normalization (no running stats)

Critic (training only, privileged simulated state): CRITIC_FIELDS = proprio + door / physics / contact /
task-progress fields. The actor never receives any critic field (tests/rl/test_observation_leakage.py).
"""
from __future__ import annotations

import math

import numpy as np

PROPRIO_FIELDS = (
    [f"robot_q_{i}" for i in range(1, 7)]           # / pi
    + [f"robot_qd_{i}" for i in range(1, 7)]        # / pi  (rad/s)
    + ["tcp_x", "tcp_y", "tcp_z"]                   # (p - TCP_CENTER) / TCP_SCALE
    + ["tcp_qw", "tcp_qx", "tcp_qy", "tcp_qz"]      # unit quaternion, canonical sign (w >= 0)
    + ["prev_action_x", "prev_action_y", "prev_action_z"]  # previous executed (clipped) normalized action
)
CRITIC_EXTRA_FIELDS = (
    ["door_e",                 # |q - q_closed| / |q_open_ref - q_closed|
     "door_q_norm",            # (q - q_closed) / (q_open_ref - q_closed)
     "door_qd",                # rad/s
     "log_J_ratio",            # log(J / J_identified)
     "log_c_ratio",            # log(c / c_identified)
     "patch_u", "patch_v", "patch_w",  # TCP in the pushing-face frame (m) / 0.3
     "patch_dist",             # distance to the pushing patch / 0.3
     "tool_door_force_peak",   # N / 50 (peak over the policy step)
     "arm_object_force_peak",  # N / 50
     "time_fraction",          # elapsed policy steps / horizon
     "hold_fraction"]          # stable-closure counter / hold steps
)
CRITIC_FIELDS = PROPRIO_FIELDS + CRITIC_EXTRA_FIELDS
PROPRIO_DIM, CRITIC_DIM = len(PROPRIO_FIELDS), len(CRITIC_FIELDS)

TCP_CENTER = (-0.60, 0.15, 0.35)
TCP_SCALE = 0.25
FORCE_SCALE = 50.0
PATCH_SCALE = 0.3


def canonical_quat(q):
    import torch

    return torch.where(q[..., :1] < 0, -q, q)


def proprio(robot_q, robot_qd, tcp_T, prev_action):
    """[B,22] float32 from torch tensors (robot_q/qd [B,6], tcp_T [B,4,4], prev_action [B,3])."""
    import torch

    from ..geometry.se3 import matrix_to_quat_torch

    c = torch.as_tensor(TCP_CENTER, dtype=tcp_T.dtype, device=tcp_T.device)
    quat = canonical_quat(matrix_to_quat_torch(tcp_T[:, :3, :3]))
    out = torch.cat([robot_q / math.pi, robot_qd / math.pi, (tcp_T[:, :3, 3] - c) / TCP_SCALE, quat,
                     prev_action.to(tcp_T.dtype)], -1)
    return out.to(torch.float32)


def preprocessing_json(crops, frame_stack: int, policy_freq: float, max_step_m: float, R_tcp,
                       control: dict | None = None) -> dict:
    """``control``: the task's control section; with ``mode: tcp_velocity`` the action contract is a TCP velocity."""
    crops = crops if isinstance(crops, (list, tuple)) else [crops]
    V = len(crops)
    out = {
        "rgb": {"layout": ("[B, H, W, 3*frame_stack] uint8, oldest frame first" if V == 1 else
                           f"[B, H, W, 3*frame_stack*{V}] uint8, oldest frame first; within a frame the views in "
                           "order (channel = s*3V + v*3 + c)"),
                "frame_stack": frame_stack, "views": V, "cameras": [c.camera for c in crops],
                "normalize": "x / 255 at network entry (inside the exported actor)", "crop": crops[0].to_json(),
                "crops": [c.to_json() for c in crops],
                "real_adapter": "parttwin1d.rendering.cropped_camera.crop_resize_real (calibrated 640x480 -> ROI)"},
        "proprio": {"fields": PROPRIO_FIELDS, "tcp_center": TCP_CENTER, "tcp_scale": TCP_SCALE,
                    "q_scale": "1/pi", "qd_scale": "1/pi", "quat": "wxyz, w >= 0",
                    "prev_action": "executed (clipped) normalized action of the previous policy step"},
        "action": {"space": "Box(-1, 1, (3,), float32), clipped before execution", "max_step_m": max_step_m,
                   "norm_bound": "||a * max_step|| <= max_step", "frame": "world (= robot base_link) TCP translation",
                   "tcp_orientation_matrix": np.asarray(R_tcp).tolist(), "policy_freq_hz": policy_freq},
    }
    if control is not None and control.get("mode") == "tcp_velocity":
        out["action"] = {
            "space": "Box(-1, 1, (3,), float32), clipped before execution", "mode": "tcp_velocity",
            "max_speed_m_s": control["max_speed_m_s"], "max_acc_m_s2": control["max_acc_m_s2"],
            "norm_bound": "||a * max_speed|| <= max_speed", "frame": "world (= robot base_link) TCP linear velocity",
            "tcp_orientation_matrix": np.asarray(R_tcp).tolist(), "policy_freq_hz": policy_freq,
            "execution": "v_des = a * max_speed held for one policy step; the commanded velocity follows v_des with "
                         "||dv/dt|| <= max_acc (same rate limiter on the robot); zero action = ramp to rest"}
        out["deployment_inputs"] = {"camera": [c.camera for c in crops],
                                    "robot_state": "joint positions + joint velocities (TCP pose by forward kinematics), "
                                                   "plus the policy's own previous action; nothing else"}
    return out
