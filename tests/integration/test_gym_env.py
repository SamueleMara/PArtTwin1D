"""PArtTwin-v1 registered with ManiSkill/gymnasium: the training entry point.

Same env class as the ManiSkill GUI. Real PhysX; one subprocess per backend.
"""
import json
import subprocess
import sys

import pytest

from tests.conftest import ROOT, requires_gpu

pytestmark = [requires_gpu, pytest.mark.physx]
CFG = ROOT / "configs" / "examples" / "hinged_box_panda.yaml"
SCRIPT = r"""
import json, sys, torch, gymnasium as gym
import parttwin1d.envs  # registers PArtTwin-v1
b, n, cfg = sys.argv[1], int(sys.argv[2]), sys.argv[3]
env = gym.make("PArtTwin-v1", config_path=cfg, num_envs=n, sim_backend=b, obs_mode="state", render_mode=None)
obs, _ = env.reset(seed=0)
u = env.unwrapped
out = {"obs": list(obs.shape), "obs_device": str(obs.device), "act": list(env.action_space.shape),
       "twin_qpos": list(u.twin.qpos.shape), "robot_qpos": list(u.agent.robot.qpos.shape), "agent": u.agent.uid}
for _ in range(20):
    obs, rew, term, trunc, info = env.step(env.action_space.sample())
out["rew"] = list(rew.shape)
out["finite"] = bool(torch.isfinite(obs).all())
env.close()
print("RESULT_JSON " + json.dumps(out))
"""


@pytest.mark.parametrize("backend,n", [("physx_cpu", 1), ("physx_cuda", 4)])
def test_gym_make_vectorized(backend, n):
    r = subprocess.run([sys.executable, "-c", SCRIPT, backend, str(n), str(CFG)], capture_output=True,
                       text=True, timeout=600, cwd=ROOT)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT_JSON ")]
    assert r.returncode == 0 and line, r.stdout[-3000:] + r.stderr[-3000:]
    d = json.loads(line[-1][len("RESULT_JSON "):])
    assert d["agent"] == "panda" and d["obs"] == [n, 20] and d["twin_qpos"] == [n, 1] and d["robot_qpos"] == [n, 9]
    assert d["act"] == ([8] if n == 1 else [n, 8]) and d["rew"] == [n] and d["finite"]
    assert d["obs_device"].startswith("cuda" if backend == "physx_cuda" else "cpu")
