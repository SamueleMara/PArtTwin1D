"""Policy-level vectorized environment of the red-fridge task (10 Hz, GPU, B parallel scenes).

One ``step(raw_action)``:

1. execute ``a = clip(raw, -1, 1)`` (the policy stores the raw Gaussian sample; saturation is logged);
2. one absolute joint target from the TCP controller (measured TCP + bounded delta, fixed orientation, IK);
3. ``action_repeat`` ManiSkill control steps (50 Hz, ``pd_joint_pos``) holding that target; contact forces
   are sampled every physics step (500 Hz) and the door error at every control step;
   (``control.mode: tcp_velocity``: the action is a TCP velocity; every control step gets a new joint position +
   velocity reference from ``TcpVelocityController``, ``pd_joint_pos_vel``)
4. reward / success / termination from the privileged state; truncation at the policy horizon;
5. automatic partial reset of finished environments (manifest starts, reset RNG stream), recording the
   final critic observation for timeout bootstrapping before the reset;
6. one batched render (3DGS + robot layer) of all environments, frame-stack update.

Physical parameters are fixed per environment between reconfigurations (``reconfigure``), which rebuild
the scene with new per-scene samples at synchronized rollout boundaries.
"""
from __future__ import annotations

import hashlib
import math
import time

import numpy as np

from . import observations as O


def _rng(stream: str, seed: int) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(f"{stream}:{seed}".encode()).hexdigest()[:15], 16))


class FridgeVecEnv:
    def __init__(self, task_path: str, *, num_envs: int, seed: int, manifest: dict, physics_samples: list,
                 sim_backend: str | None = None, visual: bool = True, device: str = "cuda", render_chunk: int = 16,
                 autoreset: bool = True, start_indices=None, identified: dict | None = None):
        import torch

        from ..rendering.batched_renderer import BatchedGaussianRenderer
        from ..rendering.cropped_camera import CropSpec
        from ..robots.doosan import build_urdf
        from ..robots.tcp_controller import (BatchedKinematics, TcpControlConfig, TcpDeltaController,
                                             TcpVelocityConfig, TcpVelocityController)
        from .config import control_mode, force_penalties_enabled
        from ..tasks.close_fridge import DoorGeometry, SuccessTracker, load_task_bundle, make_task_env, tcp_rotation

        self.bundle = load_task_bundle(task_path)
        self.task, self.twin, self.der = self.bundle
        self.B, self.seed, self.visual, self.autoreset = int(num_envs), int(seed), visual, autoreset
        self.device = torch.device(device)
        self.manifest = {k: np.asarray(v) for k, v in manifest.items()}
        self.n_manifest = len(self.manifest["door_q"])
        self.reset_rng = _rng("reset", seed)
        self.aug_rng = _rng("visual_augmentation", seed)  # reserved: no visual augmentation is applied
        self.start_indices = None if start_indices is None else np.asarray(start_indices)
        self.identified = identified or {"J": 0.3809262324852183, "c": 0.038198055845726685}
        self.geo = DoorGeometry.from_task(self.task, self.twin.urdf)
        c = self.task["control"]
        self.R_tcp = tcp_rotation(self.task)
        self.kin = BatchedKinematics(build_urdf("pointed_tip"), device=device)
        self.ctrl = TcpDeltaController(self.kin, TcpControlConfig(
            c["max_step_m"], tuple(map(tuple, self.R_tcp)), tuple(c["workspace_lo"]), tuple(c["workspace_hi"]),
            c["ik_iters"], c["ik_damping"], c["ik_pos_tol_m"], c["ik_rot_tol_rad"]))
        self.mode = control_mode(self.task)
        self.force_on = force_penalties_enabled(self.task)
        self.vctrl = None
        if self.mode == "tcp_velocity":
            self.vctrl = TcpVelocityController(self.kin, TcpVelocityConfig(
                c["max_speed_m_s"], c["max_acc_m_s2"], tuple(map(tuple, self.R_tcp)), tuple(c["workspace_lo"]),
                tuple(c["workspace_hi"]), self.der["control_dt"], c.get("orientation_gain", 10.0),
                c["ik_damping"], c["ik_pos_tol_m"], c["ik_rot_tol_rad"]), self.B)
        # TCP displacement per policy step at full action (scripted validation / release scaling)
        self.step_m = c["max_speed_m_s"] * self.der["policy_dt"] if self.vctrl is not None else c["max_step_m"]
        backend = sim_backend or self.task["sim"]["backend"]
        if backend == "physx_cpu" and self.B != 1:
            raise ValueError("physx_cpu is the single-env diagnostic mode (num_envs = 1)")
        self.physics = list(physics_samples)
        self.env = make_task_env(self.bundle, self.physics, num_envs=self.B, sim_backend=backend, visual=visual)
        self.crops = CropSpec.views_from_task(self.task)
        self.crop = self.crops[0]
        self.views = len(self.crops)
        self.renderers = []
        if visual:
            for cr in self.crops:
                cam = cr.render_camera(next(x for x in self.twin.cameras if x.name == cr.camera))
                self.renderers.append(BatchedGaussianRenderer(self.twin, cam, moving_link=self.task["moving_link"],
                                                              device=device, chunk=render_chunk))
        self.renderer = self.renderers[0] if self.renderers else None
        self.tracker = SuccessTracker(self.B, self.der["hold_steps"], self.task["success"]["q_tol_rad"],
                                      self.task["success"]["qvel_tol_rad_s"], self.device,
                                      self.task["success"].get("robot_qd_tol_rad_s"))
        self.horizon = self.der["horizon_steps"]
        self.repeat = self.der["action_repeat"]
        S, H, W = self.task["observation"]["frame_stack"], self.crop.H, self.crop.W
        # [B, S, H, W, 3V]: per frame the views side by side in the channel dim (view-major within a frame)
        self.frames = torch.zeros(self.B, S, H, W, 3 * self.views, dtype=torch.uint8, device=self.device)
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=self.device)  # noqa: E731
        self.prev_action = z(self.B, 3)
        self.elapsed = z(self.B, dt=torch.long)
        self.e_prev, self.pot_prev = z(self.B), z(self.B)
        self.closed_prev = z(self.B, dt=torch.bool)
        self.start_idx = np.zeros(self.B, int)
        self.timing = {"control_ms": 0.0, "physics_ms": 0.0, "render_ms": 0.0, "reset_ms": 0.0, "steps": 0}
        self._ep = None
        self._bind()

    # ------------------------------------------------------------------ handles
    def _bind(self):
        from ..rendering.robot_layer import BatchedRobotLayer

        e = self.env
        self.contacts = e.ensure_contacts()
        self.robot = e.agent.robot
        self.door = e.twin
        self.moving = e.twin.links_map[self.task["moving_link"]]
        from ..tasks.close_fridge import policy_sensor_uid

        self.robot_layers = [BatchedRobotLayer(e, policy_sensor_uid(i)) for i in range(self.views)] if self.visual \
            else []
        self.robot_layer = self.robot_layers[0] if self.robot_layers else None

    def physics_tensor(self):
        import torch

        J = torch.tensor([s.J for s in self.physics], dtype=torch.float32, device=self.device)
        c = torch.tensor([s.c for s in self.physics], dtype=torch.float32, device=self.device)
        return J, c

    # ------------------------------------------------------------------ state
    def _starts(self, n: int) -> np.ndarray:
        return self.reset_rng.integers(0, self.n_manifest, n)

    def state(self) -> dict:
        import torch

        rq = self.robot.get_qpos().to(torch.float64)
        rqd = self.robot.get_qvel()
        dq = self.door.get_qpos()[:, 0].to(torch.float64)
        dqd = self.door.get_qvel()[:, 0]
        tcp = self.kin.forward(rq)[0]
        return {"robot_q": rq, "robot_qd": rqd, "door_q": dq, "door_qd": dqd, "tcp_T": tcp}

    def _progress(self, st):
        e = self.geo.e(st["door_q"]).float()
        dist = self.geo.region_distance(st["tcp_T"][:, :3, 3], st["door_q"]).float()
        pot = torch_exp(-dist / self.task["reward"]["sigma_m"])
        closed = (st["door_q"] - self.task["q_closed"]).abs().float() < self.task["success"]["q_tol_rad"]
        return e, pot, closed, dist

    def actor_obs(self, st):
        B, S, H, W, C = self.frames.shape
        # [B,H,W,S*3V]: channel = s * 3V + v * 3 + rgb, oldest frame first
        rgb = self.frames.permute(0, 2, 3, 1, 4).reshape(B, H, W, S * C) if self.visual else None
        return {"rgb": rgb, "proprio": O.proprio(st["robot_q"].float(), st["robot_qd"].float(), st["tcp_T"].float(),
                                                   self.prev_action)}

    def critic_obs(self, st, peaks=None):
        import torch

        J, c = self.physics_tensor()
        u, v, w = self.geo.face_coords(st["tcp_T"][:, :3, 3], st["door_q"])
        e, _, _, dist = self._progress(st)
        qn = ((st["door_q"] - self.task["q_closed"]) / (self.task["q_open_reference"] - self.task["q_closed"])).float()
        z = torch.zeros(self.B, device=self.device)
        pk = peaks or {"tool_door": z, "arm_object": z}
        extra = torch.stack([
            e, qn, st["door_qd"].float(), torch.log(J / self.identified["J"]), torch.log(c / self.identified["c"]),
            u.float() / O.PATCH_SCALE, v.float() / O.PATCH_SCALE, w.float() / O.PATCH_SCALE, dist / O.PATCH_SCALE,
            pk["tool_door"] / O.FORCE_SCALE, pk["arm_object"] / O.FORCE_SCALE,
            self.elapsed.float() / self.horizon, self.tracker.count.float() / max(1, self.tracker.hold_steps)], -1)
        base = O.proprio(st["robot_q"].float(), st["robot_qd"].float(), st["tcp_T"].float(), self.prev_action)
        return torch.cat([base, extra], -1)

    # ------------------------------------------------------------------ rendering
    def render(self) -> "object":
        """uint8 [B,H,W,3V] composite of the live state (3DGS + robot), views concatenated along channels."""
        import torch

        from ..rendering.batched_renderer import pose_to_matrix
        from ..rendering.robot_layer import composite_batched

        t0 = time.perf_counter()
        T = pose_to_matrix(self.moving.pose.raw_pose)
        imgs = []
        for i, (renderer, layer) in enumerate(zip(self.renderers, self.robot_layers)):
            img, _ = composite_batched(renderer.render(T), layer.capture(update_render=i == 0))
            imgs.append(img)
        img = imgs[0] if len(imgs) == 1 else torch.cat(imgs, -1)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.timing["render_ms"] += (time.perf_counter() - t0) * 1e3
        return img

    def _push_frames(self, img, reset_mask=None):
        import torch

        self.frames = torch.roll(self.frames, -1, dims=1)
        self.frames[:, -1] = img
        if reset_mask is not None and bool(reset_mask.any()):
            self.frames[reset_mask] = img[reset_mask][:, None].expand(-1, self.frames.shape[1], -1, -1, -1)

    # ------------------------------------------------------------------ episodes
    def _new_episode_stats(self, idx):
        import torch

        if self._ep is None:
            z = lambda dt=torch.float32: torch.zeros(self.B, dtype=dt, device=self.device)  # noqa: E731
            self._ep = {k: z() for k in ("return", "length", "peak_tool_door_N", "peak_arm_object_N", "peak_tool_body_N",
                                         "ik_fail", "saturated", "norm_clipped", "ws_clipped", "path_m", "smooth",
                                         "contact_steps", "force_sum_N", "success_step", "unsafe_steps")}
            self._ep_terms = {}
        for k in self._ep:
            self._ep[k][idx] = 0
        self._ep["success_step"][idx] = -1
        for k in self._ep_terms:
            self._ep_terms[k][idx] = 0

    def _reset_envs(self, idx_np: np.ndarray, starts: np.ndarray | None = None):
        import torch

        t0 = time.perf_counter()
        starts = self._starts(len(idx_np)) if starts is None else starts
        idx = torch.as_tensor(idx_np, device=self.device, dtype=torch.long)
        opts = {"door_q": self.manifest["door_q"][starts], "robot_q": self.manifest["robot_q"][starts]}
        if len(idx_np) == self.B:
            self.env.reset(options=opts) if self._ep is not None else self.env.reset(seed=self.seed, options=opts)
        else:
            # ManiSkill 3.0.1 resets the controllers AFTER restoring the all-ones reset mask, which rewrites the
            # joint targets of the untouched envs to their current qpos; keep their commanded targets instead.
            ctrls = getattr(self.env.agent.controller, "controllers", {"arm": self.env.agent.controller})
            saved = [(c, k, getattr(c, k).clone()) for c in ctrls.values()
                     for k in ("_target_qpos", "_start_qpos", "_target_qvel") if getattr(c, k, None) is not None]
            self.env.reset(options={**opts, "env_idx": idx})
            keep = torch.ones(self.B, dtype=torch.bool, device=self.device)
            keep[idx] = False
            for c, k, v in saved:
                getattr(c, k)[keep] = v[keep]
        self.start_idx[idx_np] = starts
        st = self.state()
        e, pot, closed, _ = self._progress(st)
        self.e_prev[idx], self.pot_prev[idx], self.closed_prev[idx] = e[idx], pot[idx], closed[idx]
        self.prev_action[idx] = 0
        if self.vctrl is not None:
            self.vctrl.reset(idx)
        self.elapsed[idx] = 0
        self.tracker.reset(idx)
        self._new_episode_stats(idx)
        self.timing["reset_ms"] += (time.perf_counter() - t0) * 1e3
        return st

    def reset(self, starts=None):
        import torch

        idx = np.arange(self.B)
        if starts is None and self.start_indices is not None:
            starts = self.start_indices[: self.B]
        st = self._reset_envs(idx, starts)
        if self.visual:
            img = self.render()
            self._push_frames(img, torch.ones(self.B, dtype=torch.bool, device=self.device))
        return self.actor_obs(st), self.critic_obs(st)

    def reconfigure(self, physics_samples: list, starts=None):
        """New per-env physical parameters: rebuilds the scene (synchronized boundary), then full reset."""
        import torch

        self.physics = list(physics_samples)
        self.env.set_physics_samples(self.physics)
        starts = self._starts(self.B) if starts is None else starts
        self.env.reset(options={"reconfigure": True, "door_q": self.manifest["door_q"][starts],
                                "robot_q": self.manifest["robot_q"][starts]})
        self._bind()
        self._ep = None
        st = self._reset_envs(np.arange(self.B), starts)
        if self.visual:
            img = self.render()
            self._push_frames(img, torch.ones(self.B, dtype=torch.bool, device=self.device))
        return self.actor_obs(st), self.critic_obs(st)

    # ------------------------------------------------------------------ step
    def step(self, raw_action, action_override=None):
        import torch

        from ..tasks.close_fridge import reward_terms

        t0 = time.perf_counter()
        raw = raw_action.to(self.device, torch.float32)
        a = raw.clamp(-1.0, 1.0) if action_override is None else action_override
        st0 = self.state()
        tcp0 = st0["tcp_T"][:, :3, 3]
        if self.vctrl is None:
            ct = self.ctrl.target(st0["robot_q"], a)
            q_t = ct["q_target"].to(torch.float32)
        else:
            ct = {"norm_clipped": self.vctrl.begin(st0["robot_q"], a)}
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        self.contacts.reset_peaks()
        qc = self.task["q_closed"]
        err_max = torch.zeros(self.B, device=self.device, dtype=torch.float64)
        for k in range(self.repeat):
            if self.vctrl is None:
                self.env.step(q_t)
            else:
                ref = self.vctrl.step()
                q_t = ref["q_ref"].to(torch.float32)
                self.env.step(torch.cat([q_t, ref["qd_ref"].to(torch.float32)], -1))
                ct["ik_ok"] = ref["ik_ok"] if k == 0 else ct["ik_ok"] & ref["ik_ok"]
                ct["ws_clipped"] = ref["ws_clipped"] if k == 0 else ct["ws_clipped"] | ref["ws_clipped"]
            err_max = torch.maximum(err_max, (self.door.get_qpos()[:, 0].to(torch.float64) - qc).abs())
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t2 = time.perf_counter()
        st = self.state()
        peaks = dict(self.contacts.peak)
        track = (st["robot_q"].float() - q_t).abs().amax(-1)
        finite = torch.isfinite(st["robot_q"]).all(-1) & torch.isfinite(st["door_q"])
        ctrl_fail = (~finite) | (track > self.task["control"]["tracking_fail_rad"])
        e, pot, closed, dist = self._progress(st)
        robot_qd = torch.linalg.norm(st["robot_qd"].float(), dim=-1)
        first, _ = self.tracker.update((st["door_q"] - qc).abs().float(), st["door_qd"].float(), err_max.float(),
                                       st["robot_qd"].float().abs().amax(-1))
        f = self.task["force"]
        if self.force_on:
            thr = f["tool_door_threshold_N"]
            force_cost = torch.relu(peaks["tool_door"] - thr) / thr
            if f.get("cost_cap") is not None:
                force_cost = force_cost.clamp(max=f["cost_cap"])
            # unintended contact: any arm link, or the tool on the fridge body
            unsafe = torch.maximum(peaks["arm_object"], peaks["tool_body"]) > f["unintended_threshold_N"]
        else:
            force_cost = torch.zeros(self.B, device=self.device)
            unsafe = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        self.elapsed += 1
        terminated = first | ctrl_fail | (unsafe & bool(f["terminate_on_unsafe"]))
        truncated = (self.elapsed >= self.horizon) & ~terminated
        done = terminated | truncated
        reward, terms = reward_terms(self.task, e_prev=self.e_prev, e_now=e, pot_prev=self.pot_prev, pot_now=pot,
                                     closed_prev=self.closed_prev, closed_now=closed, first_success=first,
                                     a_now=a, a_prev=self.prev_action, force_cost=force_cost, unsafe=unsafe,
                                     final_qd=robot_qd * done.float(), robot_qd=robot_qd,
                                     final_door_qd=st["door_qd"].float().abs() * done.float())
        # ---- episode statistics
        ep = self._ep
        ep["return"] += reward
        ep["length"] += 1
        ep["peak_tool_door_N"] = torch.maximum(ep["peak_tool_door_N"], peaks["tool_door"])
        ep["peak_arm_object_N"] = torch.maximum(ep["peak_arm_object_N"], peaks["arm_object"])
        ep["peak_tool_body_N"] = torch.maximum(ep["peak_tool_body_N"], peaks["tool_body"])
        ep["ik_fail"] += (~ct["ik_ok"]).float()
        ep["saturated"] += (raw.abs() > 1).any(-1).float()
        ep["norm_clipped"] += ct["norm_clipped"].float()
        ep["ws_clipped"] += ct["ws_clipped"].float()
        ep["path_m"] += torch.linalg.norm(st["tcp_T"][:, :3, 3] - tcp0, dim=-1).float()
        ep["smooth"] += ((a - self.prev_action) ** 2).mean(-1)
        incontact = peaks["tool_door"] > 0
        ep["contact_steps"] += incontact.float()
        ep["force_sum_N"] += peaks["tool_door"]
        ep["success_step"] = torch.where(first, ep["length"], ep["success_step"])
        for k, v in terms.items():
            self._ep_terms.setdefault(k, torch.zeros(self.B, device=self.device))
            self._ep_terms[k] += v
        ep["unsafe_steps"] += unsafe.float()
        info = {"terms": terms, "success": first, "ctrl_fail": ctrl_fail, "unsafe": unsafe, "e": e, "robot_qd": robot_qd,
                "door_q": st["door_q"].float(), "door_qd": st["door_qd"].float(), "peaks": peaks,
                "ik_ok": ct["ik_ok"], "track_err": track, "dist": dist}
        self.prev_action = a.clone()
        self.e_prev, self.pot_prev, self.closed_prev = e, pot, closed
        info["final_critic_obs"] = None
        info["episodes"] = []
        reset_mask = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        if bool(done.any()):
            didx = torch.nonzero(done)[:, 0]
            info["done_idx"] = didx
            info["final_critic_obs"] = self.critic_obs(st, peaks)[didx]
            info["episodes"] = self._collect(didx, terminated, truncated, first, ctrl_fail, unsafe, e, st)
            if self.autoreset:
                self._reset_envs(didx.cpu().numpy())
                reset_mask[didx] = True
                st = self.state()
        self.timing["control_ms"] += (t1 - t0) * 1e3
        self.timing["physics_ms"] += (t2 - t1) * 1e3
        self.timing["steps"] += 1
        if self.visual:
            self._push_frames(self.render(), reset_mask)
        peaks_next = {k: v.masked_fill(reset_mask, 0.0) for k, v in peaks.items()}
        return self.actor_obs(st), self.critic_obs(st, peaks_next), reward, terminated, truncated, info

    def _collect(self, didx, terminated, truncated, first, ctrl_fail, unsafe, e, st):
        import torch

        rows = []
        ep = {k: v[didx].cpu().numpy() for k, v in self._ep.items()}
        terms = {k: v[didx].cpu().numpy() for k, v in self._ep_terms.items()}
        cols = {"terminated": terminated, "truncated": truncated, "success": self.tracker.done, "ctrl_fail": ctrl_fail,
                "unsafe": unsafe, "final_e": e, "final_door_q": st["door_q"], "final_door_qd": st["door_qd"],
                "final_robot_qd": torch.linalg.norm(st["robot_qd"].float(), dim=-1)}
        cols = {k: v[didx].float().cpu().numpy() for k, v in cols.items()}
        for j, b in enumerate(didx.cpu().numpy().tolist()):
            r = {"env": b, "physics_sample": self.physics[b].sample_id, "J": self.physics[b].J, "c": self.physics[b].c,
                 "start_index": int(self.start_idx[b]),
                 "start_open_fraction": float(self.manifest["open_fraction"][self.start_idx[b]])}
            r.update({k: float(v[j]) for k, v in ep.items()})
            r.update({f"term_{k}": float(v[j]) for k, v in terms.items()})
            r.update({k: float(v[j]) for k, v in cols.items()})
            r["time_to_close_s"] = r["success_step"] * self.der["policy_dt"] if r["success_step"] >= 0 else None
            rows.append(r)
        return rows

    def close(self):
        self.env.close()


def torch_exp(x):
    import torch

    return torch.exp(x)
