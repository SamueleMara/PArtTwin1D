"""Real PhysX contact: the Panda (ManiSkill pd_ee_delta_pos, IK) pushes the twin's door.

    python tests/integration/_robot_push.py physx_cpu|physx_cuda <config_with_robot.yaml>
Prints RESULT_JSON with the door angle / TCP trajectory.
"""
from __future__ import annotations

import json
import sys

import numpy as np


def main(backend, cfg_path):
    import torch

    from parttwin1d.config import load_config
    from parttwin1d.sim.env import _env_class

    cfg = load_config(cfg_path)
    env = _env_class()(twin_config=cfg, num_envs=1, sim_backend=backend, render_backend="none",
                       obs_mode="state_dict", reward_mode="none", control_mode="pd_ee_delta_pos")
    env.reset(seed=0)
    dev = env.device
    tcp = lambda: env.agent.tcp.pose.p[0].detach().cpu().numpy().astype(float)
    door = lambda: float(env.twin.get_qpos()[0, 0])
    out = {"tcp_start": tcp().tolist(), "door_start": door()}

    R_wb = cfg.robot.T_world_base[:3, :3]  # pd_ee_delta_pos deltas are in the robot ROOT frame

    def go(target, steps, gripper=-1.0):
        for _ in range(steps):
            d_world = (np.asarray(target) - tcp()) / 0.1
            d = np.clip(R_wb.T @ d_world, -1, 1) * 0.6
            a = torch.tensor([[*d, gripper]], dtype=torch.float32, device=dev)
            env.step(a)
        return tcp()

    pre = go([0.42, -0.12, 0.34], 120)  # in front of the door at handle height (no contact)
    out["pre_push_tcp"] = pre.tolist()
    out["door_before_push"] = door()
    traj = []
    for _ in range(8):  # push towards +y in stages
        go([0.42, 0.10, 0.34], 15)
        traj.append(door())
    out["door_after_push"] = door()
    out["door_traj"] = traj
    out["tcp_end"] = tcp().tolist()
    lim = env.twin.get_qlimits()[0, 0].tolist()
    out["door_limits"] = lim
    env.close()
    return out


if __name__ == "__main__":
    print("RESULT_JSON " + json.dumps(main(sys.argv[1], sys.argv[2])))
