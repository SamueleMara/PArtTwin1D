"""Subprocess: URDF Coulomb hinge friction semantics on the hinged-box fixture. Prints RESULT_JSON."""
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

from parttwin1d.config import load_config
from parttwin1d.sim.articulation import ArticulationDriver
from parttwin1d.sim.env import create_env

root = Path(sys.argv[1])
F = 0.2
src = (root / "examples/hinged_box/model.urdf").read_text()
tmp = Path(tempfile.mkdtemp())
text, n = re.subn(r'<dynamics damping="0.1" friction="0"/>', f'<dynamics damping="0.1" friction="{F}"/>', src)
assert n == 1, "fixture hinge <dynamics> changed"
(tmp / "model.urdf").write_text(text)
d = yaml.safe_load((root / "configs/examples/hinged_box.yaml").read_text())
d["urdf"] = str(tmp / "model.urdf")
for k in d["links"]:
    d["links"][k]["ply"] = str(root / "examples/hinged_box" / Path(d["links"][k]["ply"]).name)
(tmp / "cfg.yaml").write_text(yaml.safe_dump(d))
cfg = load_config(tmp / "cfg.yaml")
env = create_env(cfg)
env.reset(seed=0)
drv = ArticulationDriver(env, cfg)
drv.set_joint_kinematic("door_hinge", 0.5)
out = {}
for tau in (0.15, 0.25, 0.5):  # below / above the friction torque (hinge axis is vertical: no gravity torque)
    drv.set_joint_kinematic("door_hinge", 0.5)
    drv.step_dynamics(25, joint_force=np.array([tau]))
    q1 = float(drv.get_q()[0])
    drv.step_dynamics(25, joint_force=np.array([tau]))
    out[str(tau)] = {"dq_first": q1 - 0.5, "dq_second": float(drv.get_q()[0]) - q1}
drv.set_drive_mode("pd")
drv.set_drive_mode("free")
j = env.unwrapped.twin.get_active_joints()[0]
out["free_drive_restored"] = [float(j.stiffness.reshape(-1)[0]), float(j.damping.reshape(-1)[0]),
                              float(j.force_limit.reshape(-1)[0])]
env.close()
print("RESULT_JSON " + json.dumps(out))
