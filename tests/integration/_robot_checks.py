"""Real ManiSkill Panda agent + twin in one PhysX scene (one process per backend).

    python tests/integration/_robot_checks.py physx_cpu|physx_cuda <config_with_robot.yaml>
"""
from __future__ import annotations

import json
import sys

import numpy as np


def main(backend, cfg_path):
    from parttwin1d.config import load_config
    from parttwin1d.evaluation.consistency import pose_error
    from parttwin1d.sim.articulation import ArticulationDriver
    from parttwin1d.sim.env import create_env

    cfg = load_config(cfg_path)
    env = create_env(cfg, backend)
    obs, _ = env.reset(seed=0)
    d = ArticulationDriver(env, cfg)
    r = d.robot
    s = d.snapshot("reset")
    out = {"uid": env.agent.uid, "control_mode": env.control_mode, "dof": r.dof,
           "action_joints": r.action_joints, "obs_agent": sorted(obs["agent"]),
           "base_pose_err": pose_error(s.T_world_robot_link["panda_link0"], cfg.robot.T_world_base),
           "q0_vs_rest": float(np.abs(s.robot_q - r.keyframe("rest")).max()),
           "snapshot_robot_links": len(s.T_world_robot_link), "snapshot_json_robot": "robot" in s.to_json()}
    q0 = r.get_q()
    d.step_dynamics(100)
    out["hold_2s_max_drift"] = float(np.abs(r.get_q() - q0).max())
    t = r.target.copy()
    t[0] += 0.3
    t[3] += 0.2
    t[7] = 0.0
    r.set_target(t)
    d.step_dynamics(100)
    q = r.get_q()
    out["pd_arm_err"] = float(np.abs(q[:7] - t[:7]).max())
    out["gripper_closed"] = q[7:].tolist()
    t[7] = 0.03
    r.set_target(t)
    d.step_dynamics(60)
    out["gripper_0p03"] = r.get_q()[7:].tolist()
    r.set_q_kinematic(r.q0)
    out["kinematic_err"] = float(np.abs(r.get_q() - r.q0).max())
    d.step_dynamics(25)  # holds where it was teleported (controller targets synced)
    out["post_teleport_drift"] = float(np.abs(r.get_q() - r.q0).max())
    out["door_untouched"] = float(d.get_q()[0])
    env.close()
    return out


if __name__ == "__main__":
    print("RESULT_JSON " + json.dumps(main(sys.argv[1], sys.argv[2])))
