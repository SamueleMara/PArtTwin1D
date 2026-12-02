"""GPU checks for tests/rl, one per subprocess (GPU PhysX can be enabled only once per process).

    python tests/rl/_gpu_checks.py <check>   -> prints ``RESULT <json>`` on the last line
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TASK = str(ROOT / "configs" / "rl" / "red_fridge_task.yaml")
TASK2 = str(ROOT / "configs" / "rl" / "red_fridge_task_two_cams.yaml")
CACHE = str(ROOT / "runs" / "cache")
J0, C0 = 0.3809262324852183, 0.038198055845726685


def _manifest():
    from parttwin1d.tasks.close_fridge import load_or_build_manifest

    return load_or_build_manifest(TASK, CACHE)[0]


def _nominal(n, prefix="t"):
    from parttwin1d.sim.domain_randomization import PhysicsSample

    return [PhysicsSample(f"{prefix}{i}", J0, C0, 0.0, 1.0) for i in range(n)]


def check_physics():
    """T06 / T07: per-env effective inertia + damping, torque responses (independent envs)."""
    from parttwin1d.sim.domain_randomization import PhysicsSample
    from parttwin1d.sim.physics_validation import torque_response
    from parttwin1d.tasks.close_fridge import load_task_bundle, make_task_env

    grid = [(1, 1), (0.2, 1), (5, 1), (1, 10), (1, 0.1), (0.05, 13)]
    S = [PhysicsSample(f"g{i}", J0 * k, C0 * m, 0.0, k) for i, (k, m) in enumerate(grid)]
    env = make_task_env(load_task_bundle(TASK), S, num_envs=len(S), sim_backend="physx_cuda", visual=False)
    eff = [r["effective"] for r in env.physics_records]
    r = torque_response(env)
    env.close()
    return {"requested_J": [s.J for s in S], "effective_J": [e["J_axis"] for e in eff],
            "requested_c": [s.c for s in S], "effective_c": [e["drive_damping"] for e in eff],
            "stiffness": [e["drive_stiffness"] for e in eff], "armature": [e["armature"] for e in eff],
            "mass_ratio": [e["mass"] / 1e-6 for e in eff], "torque": r}


def check_physics_cpu():
    from parttwin1d.sim.domain_randomization import PhysicsSample
    from parttwin1d.sim.physics_validation import torque_response
    from parttwin1d.tasks.close_fridge import load_task_bundle, make_task_env

    env = make_task_env(load_task_bundle(TASK), [PhysicsSample("c", J0, C0, 0.0, 1.0)], num_envs=1,
                        sim_backend="physx_cpu", visual=False)
    r = torque_response(env)
    env.close()
    return r


def check_partial_reset():
    """T05: reset a subset; untouched envs keep sim state, frames, counters, controller targets."""
    import torch

    from parttwin1d.rl.vec_env import FridgeVecEnv

    env = FridgeVecEnv(TASK, num_envs=6, seed=3, manifest=_manifest(), physics_samples=_nominal(6), visual=True)
    env.reset()
    a = torch.tensor([[0.5, -0.3, 0.2]], device="cuda").repeat(6, 1)
    for _ in range(4):
        env.step(a)
    snap = lambda: {"robot_q": env.robot.get_qpos().clone(), "door_q": env.door.get_qpos().clone(),  # noqa: E731
                    "frames": env.frames.clone(), "elapsed": env.elapsed.clone(), "prev_action": env.prev_action.clone(),
                    "hold": env.tracker.count.clone(),
                    "target": env.env.agent.controller.controllers["arm"]._target_qpos.clone()}
    before = snap()
    idx = np.array([1, 4])
    env._reset_envs(idx)
    if env.visual:
        img = env.render()
        mask = torch.zeros(6, dtype=torch.bool, device="cuda")
        mask[torch.as_tensor(idx, device="cuda")] = True
        env._push_frames(img, mask)
    after = snap()
    keep = [0, 2, 3, 5]
    res = {}
    for k in before:
        if k == "frames":  # untouched envs: frames rolled by one push -> compare the overlapping history
            res[k + "_untouched_history_shifted"] = bool(torch.equal(before[k][keep][:, 1:], after[k][keep][:, :-1]))
            res["reset_frames_all_equal"] = bool(all(torch.equal(after[k][i, 0], after[k][i, j]) for i in idx for j in range(3)))
        else:
            res[k + "_untouched_equal"] = bool(torch.equal(before[k][keep], after[k][keep]))
    res["reset_elapsed_zero"] = bool((after["elapsed"][idx] == 0).all())
    res["reset_prev_action_zero"] = bool((after["prev_action"][idx] == 0).all())
    res["reset_target_equals_qpos"] = bool(torch.allclose(after["target"][idx], after["robot_q"][idx]))
    env.close()
    return res


def check_render():
    """T10 / T11: batched == reference renderer for distinct poses; robot masks per env."""
    import torch

    from parttwin1d.rendering.batched_renderer import BatchedGaussianRenderer, pose_to_matrix
    from parttwin1d.rendering.cropped_camera import CropSpec
    from parttwin1d.rendering.gsplat_backend import ArticulatedGaussianRenderer
    from parttwin1d.rl.vec_env import FridgeVecEnv
    from parttwin1d.tasks.close_fridge import DoorGeometry, load_task_bundle

    task, twin, _ = load_task_bundle(TASK)
    crop = CropSpec.from_task(task)
    cam = crop.render_camera(next(c for c in twin.cameras if c.name == crop.camera))
    geo = DoorGeometry.from_task(task, twin.urdf)
    qs = torch.tensor([0.0, -0.15, -0.35, -0.5, task["q_closed"]], dtype=torch.float64, device="cuda")
    T = geo.T_world_moving(qs).float()
    fast = BatchedGaussianRenderer(twin, cam, moving_link="moving_link", chunk=3)
    full = BatchedGaussianRenderer(twin, cam, moving_link="moving_link", chunk=5, projection_cache=False, cull=False)
    a, b = fast.render(T), full.render(T)
    ref = ArticulatedGaussianRenderer.from_config(twin)
    ref.bind_articulation(["static_link", "moving_link"])
    per = []
    for i in range(len(qs)):
        ref.update_from_link_poses({"static_link": np.eye(4), "moving_link": T[i].double().cpu().numpy()})
        r = ref.render(cam)
        mse = ((a["rgb"][i] - r.rgb) ** 2).mean().clamp_min(1e-12)
        both = torch.isfinite(a["depth"][i]) & torch.isfinite(r.depth)
        per.append({"q": float(qs[i]), "rgb_mae_255": float((a["rgb"][i] - r.rgb).abs().mean() * 255),
                    "psnr_db": float(-10 * torch.log10(mse)), "depth_max_err_m": float((a["depth"][i] - r.depth)[both].abs().max()),
                    "alpha_max_err": float((a["alpha"][i] - r.alpha).abs().max())})
    distinct = [float((a["rgb"][0] - a["rgb"][i]).abs().mean()) for i in range(1, len(qs))]
    out = {"vs_reference": per, "cached_vs_full_rgb_max": float((a["rgb"] - b["rgb"]).abs().max()),
           "cached_vs_full_alpha_max": float((a["alpha"] - b["alpha"]).abs().max()),
           "different_poses_differ": distinct, "stats": fast.stats}
    del full, ref
    # robot layer: different robot poses per env
    man = _manifest()
    env = FridgeVecEnv(TASK, num_envs=4, seed=0, manifest=man, physics_samples=_nominal(4), visual=True)
    env.reset(starts=np.array([0, 50, 120, 200]))
    rob = env.robot_layer.capture()
    m = rob["mask"]
    out["robot_mask_pixels"] = m.flatten(1).sum(1).tolist()
    out["robot_masks_pairwise_differ"] = [bool((m[0] != m[i]).any()) for i in range(1, 4)]
    T_live = pose_to_matrix(env.moving.pose.raw_pose)
    q_live = env.door.get_qpos()[:, 0].double()
    out["live_pose_vs_geometry_max"] = float((T_live.double() - geo.T_world_moving(q_live)).abs().max())
    img = env.render()
    out["composite_robot_pixels_win"] = int((img != (env.renderer.render(T_live)["rgb"] * 255).round().to(torch.uint8)).any(-1).sum())
    env.close()
    return out


def check_crop_projection(task_path=TASK):
    """T09 (GPU part): one isotropic Gaussian (~2 px sigma, so the pixel-sampled centroid is unbiased) at a known
    world point renders centred on its predicted crop pixel (every policy view of ``task_path``)."""
    from parttwin1d.rendering.cropped_camera import CropSpec
    from parttwin1d.tasks.close_fridge import load_task_bundle

    task, twin, _ = load_task_bundle(task_path)
    errs, per_view = [], {}
    for crop in CropSpec.views_from_task(task):
        e = _crop_landmarks(twin, crop)
        per_view[crop.camera] = e
        errs += e
    return {"centroid_err_px": errs, "per_view": per_view}


def check_crop_projection_two_cams():
    return check_crop_projection(TASK2)


def _crop_landmarks(twin, crop):
    import torch
    from gsplat.rendering import rasterization

    from parttwin1d.rendering.cropped_camera import project

    spec = next(c for c in twin.cameras if c.name == crop.camera)
    cam = crop.render_camera(spec)
    errs = []
    for P in ([-0.6, 0.3, 0.3], [-0.5, 0.2, 0.4], [-0.75, 0.35, 0.2]):
        uv_full = project(spec.K, spec.T_world_camera, np.array([P]))[0]
        uv_pred = (uv_full - [crop.u0, crop.v0]) * [crop.W / crop.w, crop.H / crop.h]
        if not (5 < uv_pred[0] < crop.W - 5 and 5 < uv_pred[1] < crop.H - 5):
            continue  # landmark outside this view's ROI
        dev = "cuda"
        out, alpha, _ = rasterization(
            means=torch.tensor([P], dtype=torch.float32, device=dev), quats=torch.tensor([[1.0, 0, 0, 0]], device=dev),
            scales=torch.full((1, 3), 0.012, device=dev), opacities=torch.ones(1, device=dev),
            colors=torch.ones(1, 1, 3, device=dev), viewmats=torch.tensor(cam.viewmat, dtype=torch.float32, device=dev)[None],
            Ks=torch.tensor(cam.K, dtype=torch.float32, device=dev)[None], width=cam.width, height=cam.height,
            packed=False, eps2d=0.0)
        w = alpha[0, ..., 0]
        ys, xs = torch.meshgrid(torch.arange(cam.height, device=dev), torch.arange(cam.width, device=dev), indexing="ij")
        c = torch.stack([(w * (xs + 0.5)).sum() / w.sum(), (w * (ys + 0.5)).sum() / w.sum()]).cpu().numpy()
        errs.append(float(np.linalg.norm(c - uv_pred)))
    return errs


def check_task():
    """T04 + T03 (tracking) + T14 (time limit): scripted physical-contact closure and release, nominal physics."""
    import torch

    from parttwin1d.rl.train import scripted_validation
    from parttwin1d.rl.vec_env import FridgeVecEnv

    out = {"scripted": scripted_validation(TASK, _manifest(), 8)}
    # free-space tracking: TCP reaches the controller target within tolerance (door far away: retract outward)
    env = FridgeVecEnv(TASK, num_envs=4, seed=1, manifest=_manifest(), physics_samples=_nominal(4), visual=False,
                       autoreset=False)
    env.reset()
    errs, once = [], []
    for k in range(6):
        st = env.state()
        a = env.geo.normal_world(st["door_q"]).float() * 0.7
        ct = env.ctrl.target(st["robot_q"], a)
        p_before = st["tcp_T"][:, :3, 3]
        env.step(a)
        p_after = env.state()["tcp_T"][:, :3, 3]
        errs.append((p_after - ct["p_target"]).norm(dim=-1).max().item())
        once.append(((p_after - p_before).norm(dim=-1) - 0.007).abs().max().item())
    out["tracking_err_m"] = errs
    out["step_length_err_m"] = once
    # settling: hold the last target (zero action keeps p_target = measured TCP, so command the last target again)
    last_target = ct["p_target"]
    for _ in range(3):
        st = env.state()
        a = ((last_target - st["tcp_T"][:, :3, 3]) / env.task["control"]["max_step_m"]).float().clamp(-1, 1)
        env.step(a)
    out["settled_err_m"] = (env.state()["tcp_T"][:, :3, 3] - last_target).norm(dim=-1).max().item()
    # time limit: zero action -> truncation at the horizon, not termination
    env2_steps, trunc_at, term_any = 0, None, False
    env.reset()
    for k in range(env.horizon + 1):
        _, _, _, term, trunc, info = env.step(torch.zeros(4, 3, device="cuda"))
        term_any |= bool(term.any())
        if bool(trunc.all()) and trunc_at is None:
            trunc_at = k + 1
    out["truncated_at_step"] = trunc_at
    out["horizon"] = env.horizon
    out["terminated_with_zero_action"] = term_any
    env.close()
    return out


def check_obs():
    """T12: observation contract."""
    import torch

    from parttwin1d.rl import observations as O
    from parttwin1d.rl.vec_env import FridgeVecEnv

    env = FridgeVecEnv(TASK, num_envs=3, seed=2, manifest=_manifest(), physics_samples=_nominal(3), visual=True)
    ao, co = env.reset()
    hist = []
    for k in range(4):
        hist.append(env.render().clone())
        ao, co, *_ = env.step(torch.tensor([[0.3, 0.3, 0.0]] * 3, device="cuda"))
    newest = env.frames[:, -1]
    res = {"actor_keys": sorted(ao), "rgb_shape": list(ao["rgb"].shape), "rgb_dtype": str(ao["rgb"].dtype),
           "proprio_shape": list(ao["proprio"].shape), "proprio_dtype": str(ao["proprio"].dtype),
           "critic_shape": list(co.shape), "critic_dim": O.CRITIC_DIM, "proprio_dim": O.PROPRIO_DIM,
           "finite": bool(torch.isfinite(ao["proprio"]).all() and torch.isfinite(co).all()),
           "rgb_range": [int(ao["rgb"].min()), int(ao["rgb"].max())],
           "chronological": bool(torch.equal(ao["rgb"][..., 6:9], newest) and torch.equal(ao["rgb"][..., 0:3], env.frames[:, 0])),
           "frames_change": bool((env.frames[:, 0] != env.frames[:, 2]).any())}
    env.close()
    return res


def check_two_cams():
    """Two policy views (cam_001 + cam_002): channel layout, per-view composites, robot in both views, and the
    actor's view split returning exactly each view's frame stack."""
    import torch

    from parttwin1d.rendering.batched_renderer import pose_to_matrix
    from parttwin1d.rendering.robot_layer import composite_batched
    from parttwin1d.rl import observations as O
    from parttwin1d.rl.networks import AsymmetricAgent
    from parttwin1d.rl.vec_env import FridgeVecEnv

    env = FridgeVecEnv(TASK2, num_envs=3, seed=2, manifest=_manifest(), physics_samples=_nominal(3), visual=True)
    ao, co = env.reset(starts=np.array([0, 100, 200]))
    for _ in range(3):
        ao, co, *_ = env.step(torch.tensor([[0.3, 0.3, 0.0]] * 3, device="cuda"))
    T = pose_to_matrix(env.moving.pose.raw_pose)
    per_view = []
    for i, (r, layer) in enumerate(zip(env.renderers, env.robot_layers)):
        rob = layer.capture()
        img, _ = composite_batched(r.render(T), rob)
        per_view.append({"camera": env.crops[i].camera, "robot_pixels": rob["mask"].flatten(1).sum(1).tolist(),
                         "newest_matches_render": bool(torch.equal(env.frames[:, -1, ..., 3 * i:3 * i + 3], img))})
    agent = AsymmetricAgent(O.CRITIC_DIM, views=env.views).cuda()
    split = agent.actor.split_views(ao["rgb"])
    split_ok = all(torch.equal(split[v][..., 3 * s:3 * s + 3], env.frames[:, s, ..., 3 * v:3 * v + 3])
                   for v in range(env.views) for s in range(env.frames.shape[1]))
    with torch.no_grad():
        mu = agent.actor_mean(ao, co)
    res = {"views": env.views, "cameras": [c.camera for c in env.crops], "rgb_shape": list(ao["rgb"].shape),
           "per_view": per_view, "split_ok": bool(split_ok), "action_shape": list(mu.shape),
           "views_differ": bool((env.frames[..., 0:3] != env.frames[..., 3:6]).any()),
           "finite": bool(torch.isfinite(mu).all())}
    env.close()
    return res


TASK_V = str(ROOT / "configs" / "rl" / "red_fridge_task_velocity.yaml")


def _velocity_checks(backend: str, n: int, device: str) -> dict:
    """Velocity task: scripted rest-to-rest closure + release, free-space speed tracking, ramp to rest."""
    import torch

    from parttwin1d.rl.train import scripted_validation
    from parttwin1d.rl.vec_env import FridgeVecEnv

    from parttwin1d.robots.tcp_controller import so3_log

    out = {"scripted": scripted_validation(TASK_V, _manifest(), n, backend, device)}
    env = FridgeVecEnv(TASK_V, num_envs=n, seed=1, manifest=_manifest(), physics_samples=_nominal(n), visual=False,
                       sim_backend=backend, device=device, autoreset=False)
    env.reset()
    vmax, dt = env.task["control"]["max_speed_m_s"], env.der["policy_dt"]
    speeds, R0 = [], env.vctrl.R
    for _ in range(6):  # retract outward at 60 % speed (free space)
        st = env.state()
        a = env.geo.normal_world(st["door_q"]).float() * 0.6
        p0 = st["tcp_T"][:, :3, 3]
        env.step(a)
        speeds.append(((env.state()["tcp_T"][:, :3, 3] - p0).norm(dim=-1) / dt).tolist())
    T = env.state()["tcp_T"]
    rot = torch.linalg.norm(so3_log(R0.expand(n, 3, 3) @ T[:, :3, :3].transpose(1, 2)), dim=-1)
    rest = []
    for _ in range(5):  # zero action: ramp to rest
        _, _, _, _, _, info = env.step(torch.zeros(n, 3, device=device))
        rest.append(info["robot_qd"].max().item())
    env.close()
    out.update({"free_speed_m_s": speeds, "commanded_speed_m_s": 0.6 * vmax, "rot_err_rad": rot.max().item(),
                "robot_qd_after_stop": rest})
    return out


def check_velocity():
    return _velocity_checks("physx_cuda", 8, "cuda")


def check_velocity_cpu():
    return _velocity_checks("physx_cpu", 1, "cpu")


CHECKS = {k[6:]: v for k, v in globals().items() if k.startswith("check_")}

if __name__ == "__main__":
    r = CHECKS[sys.argv[1]]()
    print("RESULT " + json.dumps(r, default=float))
