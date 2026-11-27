"""Re-fit the static background 3DGS to the datasets' camera calibration.

The background capture refined its cam_002 pose relative to cam_000 (3.9 deg) while the
robot datasets keep the rig calibration, which the robot itself supports (real-check depth
residual 1.1-1.2 cm with the rig pose of cam_002 vs 2.5-4.5 cm with the capture's refined
pose). No rigid placement reconciles both (best compromise 25 px / 14.5 px), so the capture
cameras are re-calibrated instead: each one takes the pose of the same physical rig
camera (``camera_map``), and the Gaussians are fine-tuned on the capture's own images under
those poses. The result renders consistently from every rig camera with one placement.

Optimised: means, rotations, log-scales, opacity logits, SH (no densification / pruning).
Loss: 0.8 L1 + 0.2 (1 - SSIM) on valid pixels (rectification borders excluded) + a small
metric-depth term (camera-Z, the capture's registered depth).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def _ssim(x, y):
    import torch.nn.functional as F

    C1, C2 = 0.01 ** 2, 0.03 ** 2
    w = _gauss_window(x.device)
    mu_x = F.conv2d(x, w, padding=5, groups=3)
    mu_y = F.conv2d(y, w, padding=5, groups=3)
    sxx = F.conv2d(x * x, w, padding=5, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, w, padding=5, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, w, padding=5, groups=3) - mu_x * mu_y
    return ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2))


_W = {}


def _gauss_window(device):
    import torch

    if device not in _W:
        g = torch.tensor([math.exp(-((i - 5) ** 2) / (2 * 1.5 ** 2)) for i in range(11)], device=device)
        g = g / g.sum()
        _W[device] = (g[:, None] @ g[None, :]).expand(3, 1, 11, 11).contiguous()
    return _W[device]


def refit(ply, views, out_dir, iters: int = 3000, depth_weight: float = 0.05, log=print) -> dict:
    """views: list of dicts {name, K, T_world_cam (new, rig-calibrated), rgb uint8 HxWx3, depth HxW m or None}."""
    import torch
    from gsplat.rendering import rasterization

    from .gaussian_ply import load_gaussian_ply, write_gaussian_ply

    g = load_gaussian_ply(ply)
    dev = "cuda"
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)  # noqa: E731
    params = {
        "means": t(g.means).requires_grad_(),
        "quats": t(g.quats).requires_grad_(),
        "log_scales": t(np.log(g.scales)).requires_grad_(),
        "op_logit": t(np.log(np.clip(g.opacities, 1e-6, 1 - 1e-6) / np.clip(1 - g.opacities, 1e-6, 1))).requires_grad_(),
        "sh0": t(g.sh[:, :1]).requires_grad_(),
        "shN": t(g.sh[:, 1:]).requires_grad_(),
    }
    extent = float(np.linalg.norm(np.percentile(g.means, 98, 0) - np.percentile(g.means, 2, 0)))
    lrs = {"means": 1.6e-4 * extent, "quats": 1e-3, "log_scales": 5e-3, "op_logit": 2.5e-2, "sh0": 2.5e-3,
           "shN": 2.5e-3 / 20}
    opt = torch.optim.Adam([{"params": [p], "lr": lrs[k], "name": k} for k, p in params.items()], eps=1e-15)
    H, W = views[0]["rgb"].shape[:2]
    V = []
    for v in views:
        rgb = t(v["rgb"]) / 255.0
        valid = (rgb.sum(-1) > 0).float()
        dep = t(v["depth"]) if v.get("depth") is not None else None
        V.append({"name": v["name"], "K": t(v["K"])[None], "viewmat": t(np.linalg.inv(v["T_world_cam"]))[None],
                  "rgb": rgb, "valid": valid, "depth": dep})
    sh_degree = int(round(math.sqrt(g.sh.shape[1]))) - 1

    def render(vw):
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        out, alpha, _ = rasterization(
            means=params["means"], quats=params["quats"], scales=torch.exp(params["log_scales"]),
            opacities=torch.sigmoid(params["op_logit"]), colors=colors, viewmats=vw["viewmat"], Ks=vw["K"],
            width=W, height=H, sh_degree=sh_degree, render_mode="RGB+ED", packed=False,
            backgrounds=torch.zeros((1, 3), device=dev))
        return out[0, ..., :3], out[0, ..., 3], alpha[0, ..., 0]

    def losses(vw):
        rgb, dep, a = render(vw)
        m = vw["valid"]
        l1 = (torch.abs(rgb - vw["rgb"]).sum(-1) * m).sum() / (3 * m.sum())
        ss = _ssim(rgb.permute(2, 0, 1)[None], vw["rgb"].permute(2, 0, 1)[None])[0].mean(0)
        lss = 1 - (ss * m).sum() / m.sum()
        ld = torch.zeros((), device=dev)
        if vw["depth"] is not None:
            dm = m * (vw["depth"] > 0.1).float() * (a.detach() > 0.5).float()
            ld = (torch.abs(dep - vw["depth"]) * dm).sum() / dm.sum().clamp_min(1)
        return l1, lss, ld

    def evaluate():
        with torch.no_grad():
            return {vw["name"]: dict(zip(("l1", "dssim", "depth_l1_m"), (float(x) for x in losses(vw)))) for vw in V}

    before = evaluate()
    log(f"before: {before}")
    lr0 = lrs["means"]
    for it in range(iters):
        vw = V[it % len(V)]
        l1, lss, ld = losses(vw)
        loss = 0.8 * l1 + 0.2 * lss + depth_weight * ld
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        for gp in opt.param_groups:  # exponential decay of the position lr (x0.01 over the run)
            if gp["name"] == "means":
                gp["lr"] = lr0 * (0.01 ** (it / max(1, iters - 1)))
        if it % 500 == 0 or it == iters - 1:
            log(f"  it {it:5d} loss {float(loss):.4f} (l1 {float(l1):.4f} dssim {float(lss):.4f} depth {float(ld) * 1e3:.1f} mm)")
    after = evaluate()
    log(f"after: {after}")
    out_dir = Path(out_dir)
    pc = out_dir / "point_cloud" / f"iteration_refit_{iters}" / "point_cloud.ply"
    with torch.no_grad():
        q = params["quats"] / params["quats"].norm(dim=-1, keepdim=True)
        sh = torch.cat([params["sh0"], params["shN"]], 1)
        write_gaussian_ply(pc, params["means"].cpu().numpy(), q.cpu().numpy(), torch.exp(params["log_scales"]).cpu().numpy(),
                           torch.sigmoid(params["op_logit"]).cpu().numpy(), sh.cpu().numpy())
    cams = [{"id": i, "img_name": f"{v['name']}/frame_000000.png", "width": W, "height": H,
             "position": np.asarray(v["T_world_cam"])[:3, 3].tolist(), "rotation": np.asarray(v["T_world_cam"])[:3, :3].tolist(),
             "fx": float(v["K"][0][0]), "fy": float(v["K"][1][1])} for i, v in enumerate(views)]
    (out_dir / "cameras.json").write_text(json.dumps(cams))
    return {"ply": str(pc), "before": before, "after": after, "iters": iters, "depth_weight": depth_weight,
            "gaussians": int(len(g.means))}
