"""Subprocess: replay the recorded robot motion against the red fridge twin. Prints RESULT_JSON."""
import json
import sys

import numpy as np

from parttwin1d.config import load_config
from parttwin1d.sim.env import create_env
from parttwin1d.sim.replay import compare_to_trajectory, replay_recorded_ee

cfg_path, meas, traj = sys.argv[1:4]
cfg = load_config(cfg_path)
env = create_env(cfg)
env.reset(seed=0)
coulomb = env.unwrapped.coulomb_joints
j = env.unwrapped.twin.get_active_joints()[0]
drive = [float(j.stiffness.reshape(-1)[0]), float(j.damping.reshape(-1)[0]), float(j.force_limit.reshape(-1)[0])]
env.close()
res = replay_recorded_ee(cfg, meas)
cmp = compare_to_trajectory(res, traj)
out = {"coulomb": coulomb, "drive": drive, "compare": cmp, "track_max": float(res["robot_track_err_rad"].max()),
       "q_start": float(res["object_q"][0, 0]), "ik_max_pos_err_m": res["ik_max_pos_err_m"]}
print("RESULT_JSON " + json.dumps(out))
