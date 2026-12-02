"""GPU throughput / memory benchmark of the visual training step for several num_envs (one subprocess each).

    python -m parttwin1d.rl.benchmark --task-config configs/rl/red_fridge_task.yaml --num-envs 1 4 16 32 64 128 256

Per B: warm-up, then timed policy steps (random actions; synchronized only at measurement boundaries):
TCP control + IK, physics (5 control x 10 physics steps), 3DGS (transport + rasterization), robot layer +
composite, policy inference, and one PPO update on a B x rollout_steps buffer; policy transitions / s, peak
allocated / reserved torch memory and whole-device used memory (nvidia-smi). Stops at the first OOM / failure
(larger B are not attempted). Writes ``<out>/benchmark.json`` and ``benchmark.md``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def _device_used_mib() -> float | None:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                                      text=True).strip().splitlines()[0]
        used, total = (float(v) for v in out.split(","))
        return used
    except Exception:
        return None


def bench_one(task, B: int, steps: int, chunk: int, rollout_steps: int, cache: str) -> dict:
    import torch

    from ..sim.domain_randomization import PhysicsSample
    from ..tasks.close_fridge import load_or_build_manifest
    from . import observations as O
    from .config import load_ppo
    from .networks import AsymmetricAgent
    from .ppo import ppo_update
    from .rollout_buffer import RolloutBuffer
    from .vec_env import FridgeVecEnv

    man, _ = load_or_build_manifest(task, cache)
    S = [PhysicsSample(f"b{i}", 0.3809262324852183, 0.038198055845726685, 0.0, 1.0) for i in range(B)]
    env = FridgeVecEnv(task, num_envs=B, seed=0, manifest=man, physics_samples=S, visual=True, render_chunk=chunk)
    agent = AsymmetricAgent(O.CRITIC_DIM, views=env.views).cuda()
    ao, co = env.reset()
    for _ in range(3):
        raw, _, _ = agent.act(ao, co)
        ao, co, *_ = env.step(raw)
    for k in env.timing:
        env.timing[k] = 0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_inf = 0.0
    t0 = time.perf_counter()
    for _ in range(steps):
        ti = time.perf_counter()
        raw, _, _ = agent.act(ao, co)
        torch.cuda.synchronize()
        t_inf += time.perf_counter() - ti
        ao, co, *_ = env.step(raw)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    n = env.timing["steps"]
    # robot-layer share of the render time
    tr = time.perf_counter()
    for _ in range(3):
        for i, layer in enumerate(env.robot_layers):
            layer.capture(update_render=i == 0)
    torch.cuda.synchronize()
    robot_ms = (time.perf_counter() - tr) / 3 * 1e3
    # PPO update on a full-size buffer
    ppo = load_ppo(Path(task).parent / "ppo_rgb.yaml")
    buf = RolloutBuffer(rollout_steps, B, rgb_shape=tuple(ao["rgb"].shape[1:]), proprio_dim=O.PROPRIO_DIM,
                        critic_dim=O.CRITIC_DIM, act_dim=3, device="cuda")
    for t in range(rollout_steps):
        buf.add(ao, co, raw, torch.zeros(B, device="cuda"), torch.zeros(B, device="cuda"), torch.zeros(B, device="cuda"),
                torch.zeros(B, dtype=torch.bool, device="cuda"), torch.zeros(B, device="cuda"))
    adv, ret = buf.compute_gae(torch.zeros(B, device="cuda"), 0.99, 0.95)
    mb = min(ppo["minibatch_size"], B * rollout_steps)
    cfg = {**ppo, "minibatch_size": mb, "target_kl": None}
    opt = torch.optim.Adam(agent.parameters(), lr=3e-4)
    tu = time.perf_counter()
    ppo_update(agent, opt, buf, adv, ret, cfg)
    torch.cuda.synchronize()
    t_update = time.perf_counter() - tu
    res = {"num_envs": B, "render_chunk": chunk, "policy_steps": n, "ms_per_policy_step": dt / n * 1e3,
           "transitions_per_s_rollout": B * n / dt,
           "ms": {"tcp_control_ik": env.timing["control_ms"] / n, "physics": env.timing["physics_ms"] / n,
                  "render_total": env.timing["render_ms"] / n, "robot_layer": robot_ms,
                  "gaussian_render_composite": env.timing["render_ms"] / n - robot_ms,
                  "reset": env.timing["reset_ms"] / n, "policy_inference": t_inf / n * 1e3},
           "ppo_update_s": t_update, "ppo_update_ms_per_transition": t_update / (B * rollout_steps) * 1e3,
           "gaussians_per_env": env.renderer.N, "image": list(ao["rgb"].shape[1:]),
           "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
           "reserved_GiB": torch.cuda.memory_reserved() / 2 ** 30, "device_used_MiB": _device_used_mib(),
           "device_total_MiB": torch.cuda.get_device_properties(0).total_memory / 2 ** 20}
    rollout_s = rollout_steps * dt / n
    res["transitions_per_s_with_update"] = B * rollout_steps / (rollout_s + t_update)
    env.close()
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m parttwin1d.rl.benchmark", description=__doc__.splitlines()[0])
    ap.add_argument("--task-config", default="configs/rl/red_fridge_task.yaml")
    ap.add_argument("--asset-root", default=None, help="accepted for interface symmetry; assets come from the task")
    ap.add_argument("--num-envs", type=int, nargs="+", default=[1, 4, 16, 32, 64, 128, 256])
    ap.add_argument("--render-chunk", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--rollout-steps", type=int, default=128)
    ap.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    ap.add_argument("--_one", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    cache = str(Path("runs/cache"))
    if a._one is not None:
        r = bench_one(a.task_config, a._one, a.steps, a.render_chunk, a.rollout_steps, cache)
        print("BENCH_JSON " + json.dumps(r))
        return 0
    from ..tasks.close_fridge import load_or_build_manifest

    load_or_build_manifest(a.task_config, cache)
    a.out.mkdir(parents=True, exist_ok=True)
    results = []
    for B in a.num_envs:
        cmd = [sys.executable, "-m", "parttwin1d.rl.benchmark", "--task-config", a.task_config, "--_one", str(B),
               "--render-chunk", str(min(a.render_chunk, B)), "--steps", str(a.steps), "--rollout-steps",
               str(a.rollout_steps)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        line = next((l for l in p.stdout.splitlines() if l.startswith("BENCH_JSON ")), None)
        if p.returncode != 0 or line is None:
            err = (p.stderr or "").strip().splitlines()
            oom = any("out of memory" in l.lower() or "OutOfMemory" in l for l in err)
            results.append({"num_envs": B, "failed": "OOM" if oom else "error", "stderr_tail": err[-5:]})
            print(f"[benchmark] B={B}: {'OOM' if oom else 'failed'}; stopping", flush=True)
            break
        r = json.loads(line[len("BENCH_JSON "):])
        results.append(r)
        print(f"[benchmark] B={B}: {r['ms_per_policy_step']:.0f} ms/step, {r['transitions_per_s_rollout']:.0f} trans/s "
              f"(with PPO update {r['transitions_per_s_with_update']:.0f}), peak {r['peak_allocated_GiB']:.2f} GiB, "
              f"device {r['device_used_MiB']} MiB", flush=True)
    (a.out / "benchmark.json").write_text(json.dumps(results, indent=2))
    L = ["| B | ms/step | physics | IK | 3DGS+comp | robot | infer | trans/s | trans/s incl. update | peak GiB | device MiB |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if "failed" in r:
            L.append(f"| {r['num_envs']} | {r['failed']} | | | | | | | | | |")
            continue
        m = r["ms"]
        L.append(f"| {r['num_envs']} | {r['ms_per_policy_step']:.0f} | {m['physics']:.0f} | {m['tcp_control_ik']:.0f} | "
                 f"{m['gaussian_render_composite']:.0f} | {m['robot_layer']:.0f} | {m['policy_inference']:.1f} | "
                 f"{r['transitions_per_s_rollout']:.0f} | {r['transitions_per_s_with_update']:.0f} | "
                 f"{r['peak_allocated_GiB']:.2f} | {r['device_used_MiB']} |")
    (a.out / "benchmark.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
