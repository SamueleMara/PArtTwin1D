"""Subprocess: sensor cameras carry the exact config K/pose; Doosan agent + IK. Prints RESULT_JSON."""
import json
import sys

import numpy as np

from parttwin1d.config import load_config
from parttwin1d.sim.env import create_env

backend, cfg_path, real_cfg_path = sys.argv[1], sys.argv[2], sys.argv[3]
res = {}
# 1) calibrated cameras -> ManiSkill sensor cameras (synthetic fx != fy, off-centre principal point)
cfg = load_config(cfg_path)
env = create_env(cfg, sim_backend=backend, obs_mode="rgb+depth", render_backend="gpu")
env.reset(seed=0)
obs = env.unwrapped.get_obs()
res["cams"] = {}
for c in cfg.cameras:
    cam = env.unwrapped.scene.sensors[c.name].camera
    K = cam.get_intrinsic_matrix()[0].cpu().numpy()
    E = cam.get_extrinsic_matrix()[0].cpu().numpy()  # OpenCV world->camera, 3x4
    w2c = np.linalg.inv(c.T_world_camera)[:3]
    res["cams"][c.name] = {"K_err": float(np.abs(K - c.K).max()), "E_err": float(np.abs(E - w2c).max()),
                           "rgb_shape": list(obs["sensor_data"][c.name]["rgb"].shape)}
env.close()
# 2) the real Doosan rig config
from parttwin1d.robots.doosan import ik_ee_trajectory  # noqa: E402
from parttwin1d.sim.robot import RobotDriver  # noqa: E402

rcfg = load_config(real_cfg_path)
env = create_env(rcfg, sim_backend=backend)
env.reset(seed=0)
drv = RobotDriver(env)
a = env.agent
res["uid"] = a.uid
res["links"] = [link.name for link in a.robot.get_links()]
res["q0_err"] = float(np.abs(drv.get_q() - np.asarray(rcfg.robot.initial_qpos)).max())
res["n_sensor_cams"] = len(rcfg.cameras)
ee, tcp = a.ee.pose, a.tcp.pose
R = __import__("scipy.spatial.transform", fromlist=["Rotation"]).Rotation.from_quat(ee.q[0].numpy()[[1, 2, 3, 0]])
res["tcp_offset_err"] = float(np.abs(tcp.p[0].numpy() - (ee.p[0].numpy() + R.as_matrix()[:, 2] * 0.1876174)).max())
# FK -> IK round trip on random in-limit configurations (sim FK, pinocchio IK)
rng = np.random.default_rng(0)
P, RV, Q = [], [], []
for _ in range(5):
    q = drv.q0 + rng.uniform(-0.3, 0.3, 6)
    drv.set_q_kinematic(q)
    p = a.ee.pose
    P.append(p.p[0].numpy())
    RV.append(__import__("scipy.spatial.transform", fromlist=["Rotation"]).Rotation.from_quat(p.q[0].numpy()[[1, 2, 3, 0]]).as_rotvec())
    Q.append(q)
q_ik, perr, rerr, ok = ik_ee_trajectory(P, RV, seed=drv.q0)
res["ik_ok"] = bool(ok.all())
res["ik_pos_err"] = float(perr.max())
res["ik_rot_err"] = float(rerr.max())
# IK q reproduces the pose in the PhysX scene too (not only in pinocchio)
drv.set_q_kinematic(q_ik[-1])
res["ik_in_sim_err"] = float(np.linalg.norm(a.ee.pose.p[0].numpy() - P[-1]))
env.close()
print("RESULT_JSON " + json.dumps(res))
