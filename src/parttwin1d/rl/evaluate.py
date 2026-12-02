"""Common evaluation of trained policies on the predeclared distributions (configs/rl/evaluation.yaml).

    python -m parttwin1d.rl.evaluate --runs-root runs/red_fridge --config configs/rl/evaluation.yaml [--checkpoint best|last]

Every policy (method x seed) sees EXACTLY the same scenarios: start-manifest indices balanced over the opening
fraction and the same held-out physical samples per distribution (streams ``eval_*`` with the evaluation seed,
disjoint from every training stream), deterministic bounded mean actions. After a stable success the
standardized release (retraction along the door normal, then a dwell) is run as a separate evaluation
procedure, and success is reported with and without release.

Writes per run ``eval/<checkpoint>/{metrics.json, episodes.jsonl, videos/}`` and a cross-run summary
``<runs-root>/evaluation_summary.json`` with per-seed rates, mean / std across seeds and a seed-level
bootstrap 95 % CI (seeds resampled, not episodes).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def balanced_starts(manifest: dict, n: int, seed: int) -> np.ndarray:
    """n manifest indices stratified by opening fraction (n strata, one draw each)."""
    order = np.argsort(manifest["open_fraction"])
    strata = np.array_split(order, n)
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(s) for s in strata])


def evaluate_policy(agent, task_path, manifest, samples, starts, *, num_envs: int, release: bool, device="cuda",
                    video_dir=None, video_episodes: int = 0, render_chunk: int = 16, identified=None) -> list[dict]:
    import torch

    from .train import task_release
    from .vec_env import FridgeVecEnv

    rows = []
    n = len(samples)
    env = None
    for s in range(0, n, num_envs):
        chunk_s, chunk_i = samples[s:s + num_envs], starts[s:s + num_envs]
        B = len(chunk_s)
        if env is None or env.B != B:
            if env is not None:
                env.close()
            env = FridgeVecEnv(task_path, num_envs=B, seed=0, manifest=manifest, physics_samples=chunk_s,
                               visual=not agent.state_debug, device=device, render_chunk=render_chunk,
                               autoreset=False, identified=identified)
            if env.visual and getattr(agent, "views", 1) != env.views:
                raise SystemExit(f"policy trained on {getattr(agent, 'views', 1)} camera view(s), task config "
                                 f"{task_path} has {env.views}: pass the run's --task-config")
            ao, co = env.reset(starts=chunk_i)
        else:
            ao, co = env.reconfigure(chunk_s, starts=chunk_i)
        seen, frames = {}, []
        for _ in range(env.horizon):
            with torch.no_grad():
                raw, _, _ = agent.act(ao, co, deterministic=True)
            ao, co, _, _, _, info = env.step(raw)
            if video_dir is not None and s == 0 and env.visual:
                last = ao["rgb"][:video_episodes, ..., -3 * env.views:]  # newest frame, all views
                k, H, W, _ = last.shape  # views side by side
                frames.append(last.reshape(k, H, W, env.views, 3).permute(0, 1, 3, 2, 4).reshape(
                    k, H, env.views * W, 3).cpu().numpy())
            for e in info["episodes"]:
                seen.setdefault(e["env"], e)
            if len(seen) == B:
                break
        rel = task_release(env) if release else None
        for b in range(B):
            e = dict(seen[b])
            e["scenario"] = s + b
            if rel is not None:
                e["success_after_release"] = bool(e["success"]) and bool(rel["closed_after_dwell"][b])
                e["release_contact_removed"] = not rel["tool_door_contact_after_retract"][b]
            rows.append(e)
        if frames and video_dir is not None:
            from ..rendering.observations import save_gif

            video_dir.mkdir(parents=True, exist_ok=True)
            arr = np.stack(frames)  # [T, k, H, W, 3]
            for k in range(arr.shape[1]):
                save_gif(list(arr[:, k]), video_dir / f"scenario_{k:03d}.gif", 100)
    if env is not None:
        env.close()
    return rows


def summarize(rows: list[dict]) -> dict:
    f = lambda k: float(np.mean([r[k] for r in rows])) if rows else float("nan")  # noqa: E731
    t = [r["time_to_close_s"] for r in rows if r.get("time_to_close_s") is not None]
    out = {"episodes": len(rows), "success_rate": f("success"), "final_e": f("final_e"),
           "final_door_qd_abs": float(np.mean([abs(r["final_door_qd"]) for r in rows])),
           "time_to_close_s": float(np.mean(t)) if t else None, "peak_tool_door_N": f("peak_tool_door_N"),
           "peak_arm_object_N": f("peak_arm_object_N"), "path_m": f("path_m"), "smoothness": f("smooth"),
           "ctrl_fail_rate": f("ctrl_fail"), "unintended_contact_rate": float(np.mean([r["peak_arm_object_N"] > 0 for r in rows]))}
    for k in ("final_robot_qd", "peak_tool_body_N", "unsafe_steps"):
        if rows and k in rows[0]:
            out[k] = f(k)
    if rows and "success_after_release" in rows[0]:
        out["success_after_release"] = f("success_after_release")
    fails = {"timeout": sum(1 for r in rows if not r["success"] and r["truncated"]),
             "controller_failure": sum(1 for r in rows if r["ctrl_fail"]), "unsafe": sum(1 for r in rows if r["unsafe"])}
    out["failure_categories"] = fails
    return out


def seed_bootstrap(per_seed: list[float], n: int = 10000, seed: int = 0) -> dict:
    x = np.asarray(per_seed, np.float64)
    if len(x) == 0:
        return {}
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "n_seeds": len(x),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def main(argv=None) -> int:
    import torch

    from ..rendering.cropped_camera import CropSpec
    from ..sim.domain_randomization import PhysicsSampler, build_spec
    from ..tasks.close_fridge import load_or_build_manifest
    from .config import control_mode, load_dr, load_eval, load_task
    from .networks import AsymmetricAgent

    ap = argparse.ArgumentParser(prog="python -m parttwin1d.rl.evaluate", description=__doc__.splitlines()[0])
    ap.add_argument("--runs-root", required=True, type=Path)
    ap.add_argument("--config", default="configs/rl/evaluation.yaml")
    ap.add_argument("--task-config", default="configs/rl/red_fridge_task.yaml")
    ap.add_argument("--checkpoint", default="best", choices=("best", "last"))
    ap.add_argument("--episodes", type=int, default=None, help="override episodes per distribution")
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--no-release", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    ev = load_eval(a.config)
    n = a.episodes or ev["episodes_per_distribution"]
    manifest, _ = load_or_build_manifest(a.task_config, a.runs_root.parent / "cache")
    runs = sorted(p.parent.parent for p in a.runs_root.glob(f"*/seed_*/checkpoints/{a.checkpoint}.pt"))
    if not runs:
        raise SystemExit(f"no {a.checkpoint}.pt under {a.runs_root}/*/seed_*/checkpoints")
    am = json.loads((runs[0] / "asset_manifest.json").read_text())
    identified = {"J": am["physics"]["J_axis_kg_m2"]["value"], "c": am["physics"]["damping_N_m_s_rad"]["value"],
                  "friction": am["physics"]["coulomb_friction_N_m"]["value"]}
    base = Path(a.config).resolve().parent
    dists = {}
    for name, d in ev["distributions"].items():
        spec = build_spec(load_dr(base / d["dr_config"]), identified)
        dists[name] = PhysicsSampler(spec, identified["J"], ev["seed"], d.get("stream", f"eval_{name}")).sample(n)
    starts = balanced_starts(manifest, n, ev["seed"])
    summary = {"checkpoint": a.checkpoint, "episodes_per_distribution": n, "distributions": list(dists),
               "starts": starts.tolist(), "runs": {}}
    for run in runs:
        ck = torch.load(run / "checkpoints" / f"{a.checkpoint}.pt", map_location=a.device, weights_only=False)
        agent = AsymmetricAgent(**ck["agent_meta"]).to(a.device).eval()
        agent.load_state_dict(ck["agent"])
        cams = ck["preprocessing"]["rgb"].get("cameras", [ck["preprocessing"]["rgb"]["crop"]["camera"]])
        want = [c.camera for c in CropSpec.views_from_task(load_task(a.task_config))]
        if not agent.state_debug and cams != want:
            raise SystemExit(f"{run}: trained on cameras {cams}, --task-config {a.task_config} renders {want}")
        mode = control_mode(load_task(a.task_config))
        if ck["controller"]["type"] != mode:
            raise SystemExit(f"{run}: trained with control {ck['controller']['type']}, --task-config {a.task_config} "
                             f"uses {mode}")
        out = run / "eval" / a.checkpoint
        out.mkdir(parents=True, exist_ok=True)
        res = {}
        with open(out / "episodes.jsonl", "w") as fh:
            for name, samples in dists.items():
                rows = evaluate_policy(agent, a.task_config, manifest, samples, starts, num_envs=a.num_envs,
                                       release=ev["release"] and not a.no_release, device=a.device,
                                       video_dir=out / "videos" / name, video_episodes=ev["record_video_episodes"],
                                       identified=identified)
                for r in rows:
                    fh.write(json.dumps({"distribution": name, **r}, default=float) + "\n")
                res[name] = summarize(rows)
                print(f"[eval] {run.parent.name}/{run.name} {name}: success {res[name]['success_rate']:.2f}", flush=True)
        (out / "metrics.json").write_text(json.dumps(res, indent=2))
        summary["runs"][f"{run.parent.name}/{run.name}"] = res
    methods = sorted({k.split("/")[0] for k in summary["runs"]})
    summary["across_seeds"] = {
        m: {d: seed_bootstrap([v[d]["success_rate"] for k, v in summary["runs"].items() if k.startswith(m + "/")])
            for d in dists} for m in methods}
    (a.runs_root / f"evaluation_summary_{a.checkpoint}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["across_seeds"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
