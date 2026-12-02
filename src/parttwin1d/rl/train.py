"""Train one policy (one method, one seed) or run the preflight.

    python -m parttwin1d.rl.train --preflight --task-config configs/rl/red_fridge_task.yaml --asset-root "$PARTTWIN_FRIDGE_ASSET"
    python -m parttwin1d.rl.train --task-config configs/rl/red_fridge_task.yaml --ppo-config configs/rl/ppo_rgb.yaml \\
        --dr-config configs/rl/physics_informed.yaml --asset-root "$PARTTWIN_FRIDGE_ASSET" --seed 1 [--smoke]

Outputs ``runs/red_fridge[_smoke|_state_debug]/<method>/seed_<seed>/``: resolved_config.yaml, asset_manifest.json,
runtime_provenance.json, physical_samples.jsonl, reset_samples.jsonl, metrics.jsonl, checkpoints/{last,best,step_*}.pt,
actor_export/, validation/ (shared nominal-physics validation episodes), tensorboard/ (if installed).

Budgets count policy-level transitions only (num_envs per policy step); physics substeps are never samples.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]


def _git():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True).strip().splitlines()
        return {"commit": sha, "dirty_entries": len(dirty)}
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}


def runtime_provenance() -> dict:
    import gsplat
    import mani_skill
    import sapien
    import torch

    gpu = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        gpu = {"name": p.name, "total_memory_GiB": round(p.total_memory / 2 ** 30, 2), "capability": [p.major, p.minor]}
    return {"git": _git(), "python": sys.version.split()[0], "platform": platform.platform(),
            "versions": {"torch": torch.__version__, "cuda": torch.version.cuda, "mani_skill": mani_skill.__version__,
                         "sapien": sapien.__version__, "gsplat": gsplat.__version__, "numpy": np.__version__},
            "gpu": gpu, "argv": sys.argv, "time": datetime.datetime.now().isoformat(timespec="seconds")}


def _jsonl(path, rows):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")


def _agg(eps: list) -> dict:
    if not eps:
        return {}
    f = lambda k: float(np.mean([e[k] for e in eps]))  # noqa: E731
    out = {"episodes": len(eps), "success_rate": f("success"), "return": f("return"), "length": f("length"),
           "final_e": f("final_e"), "ctrl_fail_rate": f("ctrl_fail"), "peak_tool_door_N": f("peak_tool_door_N"),
           "peak_arm_object_N": f("peak_arm_object_N"), "ik_fail_per_ep": f("ik_fail"),
           "saturation_per_ep": f("saturated"), "path_m": f("path_m")}
    for k in eps[0]:
        if k.startswith("term_"):
            out[k] = f(k)
    for k in ("final_robot_qd", "peak_tool_body_N", "unsafe_steps"):
        if k in eps[0]:
            out[k] = f(k)
    t = [e["time_to_close_s"] for e in eps if e["time_to_close_s"] is not None]
    out["time_to_close_s"] = float(np.mean(t)) if t else None
    return out


def run_preflight(a, task) -> int:
    from ..tasks.close_fridge import load_or_build_manifest
    from .config import load_dr
    from .preflight import asset_manifest, report_md

    dr = {p.stem: load_dr(p) for p in (Path(a.task_config).parent / "physics_informed.yaml",
                                       Path(a.task_config).parent / "broad_dr.yaml") if p.is_file()}
    man, problems, pub = asset_manifest(task, a.asset_root, dr, a.publication)
    out = Path(a.out_root) / "preflight"
    out.mkdir(parents=True, exist_ok=True)
    extra = {}
    if not problems:
        rm, rp = load_or_build_manifest(a.task_config, Path(a.out_root) / "cache")
        extra["reset_manifest"] = {"path": str(rp), "entries": int(len(rm["door_q"])),
                                   "rejected_ik": int(rm["rejected_ik"]), "rejected_contact": int(rm["rejected_contact"]),
                                   "open_fraction_range": [float(rm["open_fraction"].min()), float(rm["open_fraction"].max())]}
        extra["scripted_closure"] = scripted_validation(a.task_config, rm, a.validate_envs, a.sim_backend)
    (out / "asset_manifest.json").write_text(json.dumps(man, indent=2))
    (out / "report.md").write_text(report_md(man, extra))
    print(report_md(man, extra))
    print(f"[preflight] wrote {out}/asset_manifest.json and report.md")
    if problems:
        print("[preflight] FAILED:", *problems, sep="\n  ")
        return 2
    if a.publication and pub:
        print("[preflight] publication mode BLOCKED:", *pub, sep="\n  ")
        return 3
    return 0


def scripted_validation(task_path, manifest, n_envs: int = 8, sim_backend=None, device: str = "cuda") -> dict:
    """Physical-contact scripted closure + release from manifest starts (nominal physics, no joint actuation)."""
    import torch

    from ..sim.domain_randomization import PhysicsSample
    from ..tasks.close_fridge import scripted_action
    from .vec_env import FridgeVecEnv

    J, c = 0.3809262324852183, 0.038198055845726685
    n = n_envs if (sim_backend or "physx_cuda") == "physx_cuda" else 1
    starts = np.linspace(0, len(manifest["door_q"]) - 1, n).round().astype(int)
    env = FridgeVecEnv(task_path, num_envs=n, seed=0, manifest=manifest, visual=False, sim_backend=sim_backend,
                       device=device,
                       physics_samples=[PhysicsSample(f"nominal-{i}", J, c, 0.0, 1.0) for i in range(n)],
                       autoreset=False, start_indices=starts)
    try:
        env.reset()
        done_at = {}
        eps = []
        for _ in range(env.horizon):
            st = env.state()
            a = scripted_action(env.geo, st["tcp_T"][:, :3, 3], st["door_q"], env.step_m,
                                rest_when_closed=env.vctrl is not None)
            _, _, _, term, trunc, info = env.step(a)
            for e in info["episodes"]:
                if e["env"] not in done_at:
                    done_at[e["env"]] = True
                    eps.append(e)
            if len(done_at) == n:
                break
        # release: retract along the door normal, then dwell with zero action; closure must hold
        rel = task_release(env)
    finally:
        env.close()
    return {"envs": n, "starts": starts.tolist(), "success": [bool(e["success"]) for e in eps],
            "time_to_close_s": [e["time_to_close_s"] for e in eps],
            "peak_tool_door_N": [round(e["peak_tool_door_N"], 2) for e in eps],
            "peak_arm_object_N": [round(e["peak_arm_object_N"], 2) for e in eps],
            "final_robot_qd": [round(e["final_robot_qd"], 4) for e in eps], "release": rel,
            "note": "scripted pusher uses privileged door geometry; validation only (no demonstration, no joint actuation)"}


def task_release(env) -> dict:
    """Standardized release (evaluation procedure): retract along the face normal, then dwell; measures closure."""
    import torch

    t = env.task["release_eval"]
    pf = env.task["sim"]["policy_freq"]
    n_ret, n_dw = int(round(t["retract_s"] * pf)), int(round(t["dwell_s"] * pf))
    scale = min(1.0, t["retract_m"] / max(1e-9, n_ret * env.step_m))
    contact_after, err = [], []
    for k in range(n_ret + n_dw):
        st = env.state()
        a = env.geo.normal_world(st["door_q"]).float() * scale if k < n_ret else torch.zeros(env.B, 3, device=env.device)
        _, _, _, _, _, info = env.step(a, action_override=a.clamp(-1, 1))
        if k == n_ret - 1:
            contact_after = (info["peaks"]["tool_door"] > 0).cpu().tolist()
        err.append((info["door_q"] - env.task["q_closed"]).abs().cpu().numpy())
    err = np.stack(err)
    tol = env.task["success"]["q_tol_rad"]
    return {"retract_m": t["retract_m"], "dwell_s": t["dwell_s"], "tool_door_contact_after_retract": contact_after,
            "closed_after_dwell": (err[-1] < tol).tolist(), "max_err_during_dwell_rad": err[n_ret:].max(0).tolist()}


def controller_json(task: dict, repeat: int) -> dict:
    """Low-level controller contract saved with checkpoints / exports (``type`` = task control mode)."""
    from .config import control_mode

    c = task["control"]
    out = {"type": control_mode(task), "max_step_m": c["max_step_m"],
           "workspace_lo": c["workspace_lo"], "workspace_hi": c["workspace_hi"],
           "tcp_orientation_rotvec": c["tcp_orientation_rotvec"],
           "T_ee_tcp_z_m": 0.1876174, "action_repeat_control_steps": repeat,
           "control_freq_hz": task["sim"]["control_freq"], "policy_freq_hz": task["sim"]["policy_freq"],
           "target": "absolute joint target from DLS IK, held for every control step of a policy step",
           "note": "simulation settings, NOT hardware safety limits"}
    if out["type"] == "tcp_velocity":
        del out["max_step_m"]
        out.update({"max_speed_m_s": c["max_speed_m_s"], "max_acc_m_s2": c["max_acc_m_s2"],
                    "orientation_gain_1_s": c.get("orientation_gain", 10.0),
                    "target": "per control step: joint position + velocity reference (pd_joint_pos_vel) by resolved "
                              "rate (DLS) from the rate-limited commanded TCP velocity; reference re-anchored at the "
                              "measured joints at every policy step; URDF joint speed limits"})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m parttwin1d.rl.train", description=__doc__.splitlines()[0])
    ap.add_argument("--task-config", default="configs/rl/red_fridge_task.yaml")
    ap.add_argument("--ppo-config", default="configs/rl/ppo_rgb.yaml")
    ap.add_argument("--dr-config", default=None)
    ap.add_argument("--asset-root", default=None, help="authoritative asset dir (or $PARTTWIN_FRIDGE_ASSET)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--total-timesteps", type=int, default=None, help="policy-level transitions")
    ap.add_argument("--smoke", action="store_true", help="smoke budget, runs/red_fridge_smoke/")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--validate-envs", type=int, default=8, help="preflight scripted closure envs")
    ap.add_argument("--publication", action="store_true", help="fail closed without identification uncertainty")
    ap.add_argument("--state-debug", action="store_true", help="DIAGNOSTIC: state-only actor (no rendering)")
    ap.add_argument("--sim-backend", default=None, choices=("physx_cuda", "physx_cpu"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--resume", action="store_true", help="resume from checkpoints/last.pt (fresh episode boundary)")
    ap.add_argument("--no-tensorboard", action="store_true")
    ap.add_argument("--render-chunk", type=int, default=None)
    a = ap.parse_args(argv)

    from .config import load_dr, load_ppo, load_task, resolved

    task = load_task(a.task_config)
    if a.preflight:
        return run_preflight(a, task)
    if not a.dr_config:
        raise SystemExit("--dr-config is required for training")
    ppo = load_ppo(a.ppo_config)
    dr = load_dr(a.dr_config)
    if a.num_envs:
        ppo["num_envs"] = a.num_envs
    if a.render_chunk:
        ppo["render_chunk"] = a.render_chunk
    if a.sim_backend == "physx_cpu":
        ppo["num_envs"] = 1
    B, T = ppo["num_envs"], ppo["rollout_steps"]
    if (B * T) % ppo["minibatch_size"]:
        ppo["minibatch_size"] = max(d for d in range(1, min(ppo["minibatch_size"], B * T) + 1) if (B * T) % d == 0)
    budget = a.total_timesteps or (ppo["smoke_timesteps"] if a.smoke else ppo["initial_training_budget"])

    from .preflight import asset_manifest

    am, problems, pub = asset_manifest(task, a.asset_root, {dr["method"]: dr}, a.publication)
    if problems:
        raise SystemExit("asset preflight failed:\n  " + "\n  ".join(problems))
    if a.publication and pub:
        raise SystemExit("publication mode blocked:\n  " + "\n  ".join(pub))
    from .config import control_mode

    n_views = 1 + len(task["observation"].get("extra_views", []))
    kind = "red_fridge_state_debug" if a.state_debug else ("red_fridge_smoke" if a.smoke else "red_fridge")
    if control_mode(task) == "tcp_velocity":  # velocity-control runs never share a folder with position ones
        kind += "_velocity"
    if n_views > 1 and not a.state_debug:  # multi-camera runs never share a folder with single-camera ones
        kind += "_two_cams" if n_views == 2 else f"_{n_views}cams"
    run_dir = Path(a.out_root) / kind / dr["method"] / f"seed_{a.seed}"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    # reset manifest BEFORE any GPU PhysX in this process (its builder uses CPU PhysX in a subprocess)
    from ..tasks.close_fridge import load_or_build_manifest

    manifest, mpath = load_or_build_manifest(a.task_config, Path(a.out_root) / "cache")

    import torch

    from ..rendering.cropped_camera import CropSpec
    from ..sim.domain_randomization import PhysicsSampler, build_spec, write_jsonl
    from ..tasks.close_fridge import tcp_rotation
    from . import observations as O
    from .export_policy import export
    from .networks import AsymmetricAgent
    from .ppo import ppo_update
    from .rollout_buffer import RolloutBuffer
    from .vec_env import FridgeVecEnv

    identified = {"J": am["physics"]["J_axis_kg_m2"]["value"], "c": am["physics"]["damping_N_m_s_rad"]["value"],
                  "friction": am["physics"]["coulomb_friction_N_m"]["value"]}
    spec = build_spec(dr, identified)
    nominal = build_spec(load_dr(Path(a.task_config).parent / "nominal.yaml"), identified)
    run_meta = {"run_id": f"{kind}/{dr['method']}/seed_{a.seed}", "method": dr["method"], "seed": a.seed,
                "num_envs": B, "total_timesteps": budget, "smoke": a.smoke, "state_debug": a.state_debug,
                "sim_backend": a.sim_backend or task["sim"]["backend"], "out_dir": str(run_dir),
                "dr_config": str(Path(a.dr_config).resolve()), "reset_manifest": str(mpath),
                "labels": (["SMOKE"] if a.smoke else []) + (["STATE_DEBUG_DIAGNOSTIC"] if a.state_debug else [])
                + ([] if a.publication else ["DEVELOPMENT (not publication mode)"])}
    cfg_all = {"task": resolved(task), "ppo": resolved(ppo), "dr": {**resolved(dr), "resolved": spec.to_json()},
               "run": run_meta}
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg_all, sort_keys=False))
    (run_dir / "asset_manifest.json").write_text(json.dumps(am, indent=2))
    (run_dir / "runtime_provenance.json").write_text(json.dumps(runtime_provenance(), indent=2))

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    sampler = PhysicsSampler(spec, identified["J"], a.seed)
    env = FridgeVecEnv(a.task_config, num_envs=B, seed=a.seed, manifest=manifest, physics_samples=sampler.sample(B),
                       sim_backend=a.sim_backend, visual=not a.state_debug, device=a.device,
                       render_chunk=ppo["render_chunk"], identified=identified)
    crops = CropSpec.views_from_task(task)
    crop = crops[0]
    S, V = task["observation"]["frame_stack"], len(crops)
    meta = dict(critic_dim=O.CRITIC_DIM, proprio_dim=O.PROPRIO_DIM, act_dim=3, frame_stack=S, image_size=crop.W,
                init_log_std=ppo["init_log_std"], state_debug=a.state_debug, views=V)
    agent = AsymmetricAgent(**meta).to(a.device)
    opt = torch.optim.Adam(agent.parameters(), lr=ppo["learning_rate"], eps=1e-5)
    preprocessing = O.preprocessing_json(crops, S, task["sim"]["policy_freq"], task["control"]["max_step_m"],
                                         tcp_rotation(task), task["control"])
    controller = controller_json(task, env.repeat)
    start_rollout, global_step, best = 0, 0, -1.0
    ck_last = run_dir / "checkpoints" / "last.pt"
    if a.resume and ck_last.is_file():
        ck = torch.load(ck_last, map_location=a.device, weights_only=False)
        agent.load_state_dict(ck["agent"])
        opt.load_state_dict(ck["optimizer"])
        start_rollout, global_step, best = ck["rollout"] + 1, ck["global_step"], ck.get("best", -1.0)
        sampler.rng.bit_generator.state = ck["physics_rng"]
        sampler.counter = ck["physics_counter"]
        env.reset_rng.bit_generator.state = ck["reset_rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        print(f"[train] resumed at rollout {start_rollout}, step {global_step} (fresh episode boundary: in-flight "
              "episodes and the physics bank were not restored)", flush=True)
        env.reconfigure(sampler.sample(B))
    tb = None
    if not a.no_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb = SummaryWriter(str(run_dir / "tensorboard"))
        except Exception as exc:
            print(f"[train] tensorboard disabled ({exc}); metrics.jsonl only", flush=True)
    rgb_shape = None if a.state_debug else (crop.H, crop.W, 3 * S * V)
    buf = RolloutBuffer(T, B, rgb_shape=rgb_shape, proprio_dim=O.PROPRIO_DIM, critic_dim=O.CRITIC_DIM, act_dim=3,
                        device=a.device)
    n_rollouts = int(np.ceil(budget / (B * T)))
    reconf = 0
    write_jsonl(run_dir / "physical_samples.jsonl",
                [{**r, "reconfiguration": reconf, "global_step": global_step} for r in env.env.physics_records],
                "a" if a.resume else "w")
    ao, co = env.reset() if not (a.resume and ck_last.is_file()) else (env.actor_obs(env.state()), env.critic_obs(env.state()))
    t_start = time.time()
    exposure = {}

    def save(path, rollout):
        torch.save({"agent": agent.state_dict(), "agent_meta": meta, "optimizer": opt.state_dict(), "rollout": rollout,
                    "global_step": global_step, "best": best, "physics_rng": sampler.rng.bit_generator.state,
                    "physics_counter": sampler.counter, "reset_rng": env.reset_rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(), "preprocessing": preprocessing, "controller": controller,
                    "config": cfg_all}, path)

    for rollout in range(start_rollout, n_rollouts):
        tr0 = time.time()
        for k in env.timing:
            env.timing[k] = 0
        buf.t = 0
        eps = []
        term_sums = {}
        for t in range(T):
            raw, logp, val = agent.act(ao, co)
            ao2, co2, rew, term, trunc, info = env.step(raw)
            fv = torch.zeros(B, device=a.device)
            if info["final_critic_obs"] is not None:
                trunc_done = trunc[info["done_idx"]] & ~term[info["done_idx"]]
                with torch.no_grad():
                    v_final = agent.value(info["final_critic_obs"])
                fv[info["done_idx"]] = v_final * trunc_done.float()
            buf.add(ao, co, raw, logp, val, rew, term | trunc, fv)
            for k, v in info["terms"].items():
                term_sums[k] = term_sums.get(k, 0.0) + float(v.mean())
            eps += info["episodes"]
            ao, co = ao2, co2
        global_step += B * T
        with torch.no_grad():
            last_v = agent.value(co)
        adv, ret = buf.compute_gae(last_v, ppo["gamma"], ppo["gae_lambda"])
        tu = time.time()
        stats = ppo_update(agent, opt, buf, adv, ret, ppo)
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        t_update = time.time() - tu
        dt = time.time() - tr0
        for e in eps:
            exposure[e["physics_sample"]] = exposure.get(e["physics_sample"], 0) + 1
        _jsonl(run_dir / "reset_samples.jsonl", [{"rollout": rollout, "env": e["env"], "start_index": e["start_index"],
                                                  "start_open_fraction": e["start_open_fraction"],
                                                  "physics_sample": e["physics_sample"]} for e in eps])
        n = max(1, env.timing["steps"])
        row = {"rollout": rollout, "global_step": global_step, "sps": B * T / dt, "rollout_s": dt, "update_s": t_update,
               "wall_clock_s": time.time() - t_start, **stats, "train": _agg(eps),
               "reward_terms_mean_per_step": {k: v / T for k, v in term_sums.items()},
               "timing_ms_per_policy_step": {k: env.timing[k] / n for k in ("control_ms", "physics_ms", "render_ms", "reset_ms")},
               "gpu_mem_GiB": {"allocated_peak": torch.cuda.max_memory_allocated() / 2 ** 30,
                               "reserved": torch.cuda.memory_reserved() / 2 ** 30} if torch.cuda.is_available() else None,
               "physics": {"J_mean": float(np.mean([s.J for s in env.physics])), "c_mean": float(np.mean([s.c for s in env.physics])),
                           "unique_samples": sampler.counter, "reconfigurations": reconf,
                           "exposure_episodes_per_sample_mean": float(np.mean(list(exposure.values()))) if exposure else 0}}
        _jsonl(run_dir / "metrics.jsonl", [row])
        tr = row["train"]
        print(f"[train {dr['method']} s{a.seed}] rollout {rollout + 1}/{n_rollouts} step {global_step} sps {row['sps']:.0f} "
              f"eps {tr.get('episodes', 0)} succ {tr.get('success_rate', float('nan')):.2f} ret {tr.get('return', float('nan')):.2f} "
              f"pl {stats['policy_loss']:.3f} vl {stats['value_loss']:.3f} kl {stats['approx_kl']:.4f} "
              f"ev {stats['explained_variance']:.2f}", flush=True)
        if tb is not None:
            for k in ("sps", "policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac", "explained_variance"):
                tb.add_scalar(f"train/{k}", row[k], global_step)
            for k, v in tr.items():
                if isinstance(v, (int, float)):
                    tb.add_scalar(f"episode/{k}", v, global_step)
        last = rollout == n_rollouts - 1
        boundary = (rollout + 1) % ppo["reconfigure_every_rollouts"] == 0 or last
        if boundary:
            if (rollout + 1) % ppo["eval_every_rollouts"] == 0 or last:
                val = validate(env, agent, PhysicsSampler(nominal, identified["J"], 0, "validation"), ppo, run_dir,
                               rollout, global_step)
                print(f"[validate] rollout {rollout + 1}: nominal success {val['success_rate']:.2f} over {val['episodes']}",
                      flush=True)
                if tb is not None:
                    tb.add_scalar("validation/success_rate", val["success_rate"], global_step)
                if val["success_rate"] >= best:
                    best = val["success_rate"]
                    save(run_dir / "checkpoints" / "best.pt", rollout)
            if not last:
                reconf += 1
                ao, co = env.reconfigure(sampler.sample(B))
                write_jsonl(run_dir / "physical_samples.jsonl",
                            [{**r, "reconfiguration": reconf, "global_step": global_step} for r in env.env.physics_records])
        if (rollout + 1) % ppo["checkpoint_every_rollouts"] == 0:
            save(run_dir / "checkpoints" / f"step_{global_step}.pt", rollout)
        save(ck_last, rollout)
    run_meta["wall_clock_s"] = time.time() - t_start
    run_meta["achieved_timesteps"] = global_step
    (run_dir / "run_summary.json").write_text(json.dumps({"requested_timesteps": budget, "achieved_timesteps": global_step,
                                                          "rollouts": n_rollouts, "wall_clock_s": run_meta["wall_clock_s"],
                                                          "best_validation_success": best,
                                                          "unique_physics_samples": sampler.counter,
                                                          "reconfigurations": reconf}, indent=2))
    if not a.state_debug:
        sample = {"rgb": ao["rgb"][:8], "proprio": ao["proprio"][:8]}
        eq = export(agent, run_dir / "actor_export", preprocessing, controller, sample_obs=sample)
        print(f"[train] actor exported: {eq}", flush=True)
    env.close()
    if tb is not None:
        tb.close()
    print(f"[train] done: {global_step} transitions in {run_meta['wall_clock_s'] / 60:.1f} min -> {run_dir}", flush=True)
    return 0


def validate(env, agent, nominal_sampler, ppo, run_dir, rollout, global_step) -> dict:
    """Shared nominal-physics validation in the training pool (fixed starts, deterministic mean actions)."""
    import torch

    B = env.B
    starts = np.linspace(0, env.n_manifest - 1, B).round().astype(int)
    ao, co = env.reconfigure(nominal_sampler.sample(B), starts=starts)
    env.autoreset = False
    seen = {}
    try:
        for _ in range(env.horizon):
            with torch.no_grad():
                raw, _, _ = agent.act(ao, co, deterministic=True)
            ao, co, _, _, _, info = env.step(raw)
            for e in info["episodes"]:
                seen.setdefault(e["env"], e)
            if len(seen) == B:
                break
    finally:
        env.autoreset = True
    eps = list(seen.values())
    out = {"rollout": rollout, "global_step": global_step, **_agg(eps)}
    (run_dir / "validation").mkdir(exist_ok=True)
    _jsonl(run_dir / "validation" / "validation.jsonl", [out])
    return out


if __name__ == "__main__":
    raise SystemExit(main())
