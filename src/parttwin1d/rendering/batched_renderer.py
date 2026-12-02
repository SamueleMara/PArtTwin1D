"""Batched articulated 3DGS rendering: B independent environments, one policy camera, on the GPU.

Per environment b the Gaussian set is {static object, moving door(q_b), background} concatenated and
rasterized in ONE gsplat call per chunk (global depth sorting; no layer pasting). Shapes::

    T_world_link   [B,L,4,4]   (only the moving link varies between envs / steps)
    means_w        [Bc,N,3]    quats_w [Bc,N,4] wxyz    scales [Bc,N,3]    opacities [Bc,N]
    colors         [Bc,1,N,3]  canonical-frame SH evaluated for the (fixed) camera
    viewmats       [Bc,1,4,4]  Ks [Bc,1,3,3]
    rgb [B,H,W,3]  depth [B,H,W] (expected optical-axis Z, m, NaN where alpha < threshold)  alpha [B,H,W]

Exactness / invariances (each checked in tests/rl/test_batched_rendering.py):

* Transport is the reference renderer's (``LinkAdapter``): mu_W = R mu_P + t, q_W = q(R) (x) q_P, scales
  unchanged, SH evaluated in the canonical PLY frame with d_P = R^T (mu_W - c_W).
* Static parts (static link, background) never move: their world means/quats and their view-dependent
  colours for the fixed camera are computed once. The moving link's colour depends on its pose only
  through SH of degree > 0; with degree 0 (the fridge asset) it is constant as well, otherwise it is
  re-evaluated per env and step.
* Static Gaussians whose 3.5 sigma footprint cannot reach the crop image (behind the near plane or
  outside the image by more than their projected radius) are dropped once. gsplat itself discards these
  (3 sigma); the culling is lossless and verified against the un-culled reference render.
* ``projection_cache`` (default): the static parts' screen-space projection (means2d, conics, depths, radii) for
  the fixed camera is computed once; per step only the moving link is projected, then the SAME per-env tile
  intersection, global depth sort and rasterization as ``gsplat.rendering.rasterization`` (RGB+ED, classic,
  packed=False, eps2d 0.3) run on the concatenation (static first, moving last, i.e. the order of the full
  path). The output is identical to the full ``rasterization`` call (test: max |diff| = 0).
* Live link poses come from the simulator on the GPU (``env.twin`` moving link ``pose.raw_pose``,
  sub-scene-local, i.e. without ManiSkill's scene offsets, the frame of the sensor cameras as well).
"""
from __future__ import annotations

import numpy as np

from ..assets.gaussian_ply import load_gaussian_ply
from ..geometry.se3 import matrix_to_quat_torch, quat_multiply
from .link_adapter import SH_C0


def pose_to_matrix(raw_pose):
    """[B,7] (p, q wxyz) -> [B,4,4] (torch)."""
    import torch

    p, q = raw_pose[:, :3], raw_pose[:, 3:7]
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)
    T = torch.zeros(raw_pose.shape[0], 4, 4, dtype=raw_pose.dtype, device=raw_pose.device)
    T[:, :3, :3] = R
    T[:, :3, 3] = p
    T[:, 3, 3] = 1
    return T


def _sh_colors(sh, degree, dirs):
    """RGB [..., N, 3] from SH coeffs [N,K,3] (canonical frame) and view dirs [..., N, 3] (canonical)."""
    import torch

    if degree == 0:
        c = sh[:, 0, :] * SH_C0 + 0.5
        return torch.clamp_min(c, 0.0).expand(*dirs.shape[:-1], 3)
    from gsplat.cuda._wrapper import spherical_harmonics

    coeffs = sh.expand(*dirs.shape[:-2], *sh.shape)
    return torch.clamp_min(spherical_harmonics(degree, dirs, coeffs) + 0.5, 0.0)


class BatchedGaussianRenderer:
    TILE = 16
    EPS2D = 0.3

    def __init__(self, twin_cfg, camera, *, moving_link: str, device: str = "cuda", chunk: int = 16,
                 cull: bool = True, cull_sigma: float = 3.5, background=None, projection_cache: bool = True):
        """camera: RenderCamera (the ROI camera: crop K, crop resolution, calibrated pose)."""
        import torch

        from ..config.schema import BACKGROUND_LINK

        self.device = torch.device(device)
        self.camera = camera
        self.chunk = int(chunk)
        r = twin_cfg.render
        self.near, self.far, self.alpha_threshold = float(r.near_plane), float(r.far_plane), float(r.alpha_threshold)
        bgc = r.background_rgb if background is None else background
        self.bg_rgb = torch.tensor(bgc, dtype=torch.float32, device=self.device)
        cam_pos = torch.as_tensor(camera.position, dtype=torch.float32, device=self.device)
        self.viewmat = torch.as_tensor(camera.viewmat, dtype=torch.float32, device=self.device)
        self.K = torch.as_tensor(camera.K, dtype=torch.float32, device=self.device)
        f32 = dict(dtype=torch.float32, device=self.device)
        static_parts, self.stats = [], {}
        moving = None
        bindings = [(b.link, b.ply, np.asarray(b.T_link_ply, np.float64)) for b in twin_cfg.links]
        if twin_cfg.background is not None:
            bindings.append((BACKGROUND_LINK, twin_cfg.background.ply, np.asarray(twin_cfg.background.T_world_ply)))
        for name, ply, T_lp in bindings:
            g = load_gaussian_ply(ply)
            mu = torch.as_tensor(g.means, **f32)
            qu = torch.as_tensor(g.quats, **f32)
            sc = torch.as_tensor(g.scales, **f32)
            op = torch.as_tensor(g.opacities, **f32)
            sh = torch.as_tensor(g.sh, **f32)
            T_lp_t = torch.as_tensor(T_lp, **f32)
            if name == moving_link:
                moving = dict(name=name, mu=mu, q=qu, sc=sc, op=op, sh=sh, deg=g.sh_degree, T_lp=T_lp_t, n=g.count)
                continue
            # fixed in the world: the static link is the fixed root (world = static_link), background T_world_ply
            R, t = T_lp_t[:3, :3], T_lp_t[:3, 3]
            mu_w = mu @ R.T + t
            q_w = quat_multiply(matrix_to_quat_torch(R[None])[0].expand(g.count, 4), qu)
            dirs = mu - (R.T @ (cam_pos - t))  # canonical-frame view directions
            col = _sh_colors(sh, g.sh_degree, dirs)
            keep = self._frustum_keep(mu_w, sc, cull_sigma) if cull else torch.ones(g.count, dtype=torch.bool,
                                                                                    device=self.device)
            self.stats[name] = {"gaussians": g.count, "kept": int(keep.sum()), "sh_degree": g.sh_degree}
            static_parts.append((mu_w[keep], q_w[keep], sc[keep], op[keep], col[keep]))
        if moving is None:
            raise ValueError(f"moving link {moving_link!r} has no Gaussian binding in the twin config")
        self.moving = moving
        self.stats[moving_link] = {"gaussians": moving["n"], "kept": moving["n"], "sh_degree": moving["deg"]}
        self.n_static = sum(p[0].shape[0] for p in static_parts)
        self.N = self.n_static + moving["n"]
        self.ms = slice(self.n_static, self.N)
        cat = lambda i: torch.cat([p[i] for p in static_parts])  # noqa: E731
        self._static = {"mu": cat(0), "q": cat(1), "sc": cat(2), "op": cat(3), "col": cat(4)}
        self._scales = torch.cat([self._static["sc"], moving["sc"]])
        self._opac = torch.cat([self._static["op"], moving["op"]])
        cam_in_moving_dirs = moving["deg"] > 0
        self._moving_const_col = None if cam_in_moving_dirs else _sh_colors(moving["sh"], 0, moving["mu"][None])[0]
        self._bufs = {}
        self.cam_pos = cam_pos
        self.projection_cache = projection_cache
        self._static_proj = self._project(self._static["mu"][None], self._static["q"][None], self._static["sc"][None],
                                          self._static["op"][None]) if projection_cache else None

    def _project(self, means, quats, scales, opac):
        from gsplat.cuda._wrapper import fully_fused_projection

        Bc = means.shape[0]
        radii, means2d, depths, conics, _ = fully_fused_projection(
            means, None, quats, scales, self.viewmat.expand(Bc, 1, 4, 4).contiguous(),
            self.K.expand(Bc, 1, 3, 3).contiguous(), self.camera.width, self.camera.height, eps2d=self.EPS2D,
            near_plane=self.near, far_plane=self.far, radius_clip=0.0, packed=False, calc_compensations=False,
            opacities=opac)
        return {"radii": radii, "means2d": means2d, "depths": depths, "conics": conics}

    def _proj_buffers(self, Bc):
        import torch

        key = ("proj", Bc)
        if key in self._bufs:
            return self._bufs[key]
        sp, ns = self._static_proj, self.n_static
        b = {"radii": torch.empty(Bc, 1, self.N, 2, dtype=sp["radii"].dtype, device=self.device),
             "means2d": torch.empty(Bc, 1, self.N, 2, device=self.device),
             "depths": torch.empty(Bc, 1, self.N, device=self.device),
             "conics": torch.empty(Bc, 1, self.N, 3, device=self.device),
             "colors": torch.empty(Bc, 1, self.N, 4, device=self.device),
             "opac": self._opac[None, None].expand(Bc, 1, -1).contiguous(),
             "bg": torch.cat([self.bg_rgb, self.bg_rgb.new_zeros(1)]).expand(Bc, 1, 4).contiguous()}
        for k in ("radii", "means2d", "depths", "conics"):
            b[k][:, :, :ns] = sp[k]
        b["colors"][:, 0, :ns, :3] = self._static["col"]
        b["colors"][:, 0, :ns, 3] = sp["depths"][0, 0]
        if self._moving_const_col is not None:
            b["colors"][:, 0, ns:, :3] = self._moving_const_col
        self._bufs[key] = b
        return b

    def _raster_cached(self, buf, Bc):
        """Projection of the moving slice + gsplat isect / rasterize on the concatenation (RGB+ED)."""
        import math

        from gsplat.cuda._wrapper import isect_offset_encode, isect_tiles, rasterize_to_pixels

        H, W, T = self.camera.height, self.camera.width, self.TILE
        pb = self._proj_buffers(Bc)
        mp = self._project(buf["means"][:, self.ms], buf["quats"][:, self.ms], buf["scales"][:, self.ms],
                           buf["opac"][:, self.ms])
        for k in ("radii", "means2d", "depths", "conics"):
            pb[k][:, :, self.ms] = mp[k]
        pb["colors"][:, :, self.ms, :3] = buf["cols"][:, :, self.ms]
        pb["colors"][:, :, self.ms, 3] = mp["depths"]
        tw, th = math.ceil(W / T), math.ceil(H / T)
        _, isect_ids, flatten_ids = isect_tiles(pb["means2d"], pb["radii"], pb["depths"], T, tw, th,
                                                packed=False, n_images=Bc)
        offsets = isect_offset_encode(isect_ids, Bc, tw, th).reshape(Bc, 1, th, tw)
        col, alphas = rasterize_to_pixels(pb["means2d"], pb["conics"], pb["colors"], pb["opac"], W, H, T, offsets,
                                          flatten_ids, backgrounds=pb["bg"], packed=False)
        out = col.clone()
        out[..., 3:] = col[..., 3:] / alphas.clamp(min=1e-10)
        return out, alphas

    # ------------------------------------------------------------------ setup helpers
    def _frustum_keep(self, mu_w, scales, k):
        import torch

        V = self.viewmat
        pc = mu_w @ V[:3, :3].T + V[:3, 3]
        z = pc[:, 2]
        rad3 = k * scales.amax(-1)
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        zc = z.clamp_min(1e-6)
        u = fx * pc[:, 0] / zc + cx
        v = fy * pc[:, 1] / zc + cy
        r_px = torch.maximum(fx, fy) * rad3 / zc + 2.0
        W, H = self.camera.width, self.camera.height
        inside = (u > -r_px) & (u < W + r_px) & (v > -r_px) & (v < H + r_px)
        return ((z + rad3) > self.near) & ((z - rad3) < self.far) & inside

    def _buffers(self, Bc):
        import torch

        if Bc in self._bufs:
            return self._bufs[Bc]
        s, m = self._static, self.moving
        means = torch.empty(Bc, self.N, 3, device=self.device)
        quats = torch.empty(Bc, self.N, 4, device=self.device)
        cols = torch.empty(Bc, 1, self.N, 3, device=self.device)
        means[:, : self.n_static] = s["mu"]
        quats[:, : self.n_static] = s["q"]
        cols[:, 0, : self.n_static] = s["col"]
        if self._moving_const_col is not None:
            cols[:, 0, self.ms] = self._moving_const_col
        buf = dict(means=means, quats=quats, cols=cols,
                   scales=self._scales.expand(Bc, -1, -1).contiguous(), opac=self._opac.expand(Bc, -1).contiguous(),
                   viewmats=self.viewmat.expand(Bc, 1, 4, 4).contiguous(), Ks=self.K.expand(Bc, 1, 3, 3).contiguous(),
                   bg=self.bg_rgb.expand(Bc, 1, 3).contiguous())
        self._bufs[Bc] = buf
        return buf

    # ------------------------------------------------------------------ render
    def render(self, T_world_moving):
        """T_world_moving [B,4,4] (live moving-link poses) -> dict rgb [B,H,W,3] float 0..1, depth, alpha."""
        import torch
        from gsplat.rendering import rasterization

        m = self.moving
        B = T_world_moving.shape[0]
        H, W = self.camera.height, self.camera.width
        rgb = torch.empty(B, H, W, 3, device=self.device)
        depth = torch.empty(B, H, W, device=self.device)
        alpha = torch.empty(B, H, W, device=self.device)
        with torch.no_grad():
            T_wp = T_world_moving.to(torch.float32) @ m["T_lp"]  # [B,4,4] world <- moving PLY
            q_wp = matrix_to_quat_torch(T_wp[:, :3, :3])
            for s in range(0, B, self.chunk):
                e = min(B, s + self.chunk)
                Bc = e - s
                buf = self._buffers(Bc)
                R, t = T_wp[s:e, :3, :3], T_wp[s:e, :3, 3]
                torch.baddbmm(t[:, None, :], m["mu"].expand(Bc, -1, -1), R.transpose(1, 2),
                              out=buf["means"][:, self.ms])
                buf["quats"][:, self.ms] = quat_multiply(q_wp[s:e, None, :].expand(Bc, m["n"], 4),
                                                         m["q"].expand(Bc, -1, -1))
                if self._moving_const_col is None:
                    cam_p = torch.einsum("bji,bj->bi", R, self.cam_pos[None] - t)  # camera in each PLY frame
                    dirs = m["mu"][None] - cam_p[:, None, :]
                    buf["cols"][:, 0, self.ms] = _sh_colors(m["sh"], m["deg"], dirs)
                if self.projection_cache:
                    out, alphas = self._raster_cached(buf, Bc)
                else:
                    out, alphas, _ = rasterization(
                        means=buf["means"], quats=buf["quats"], scales=buf["scales"], opacities=buf["opac"],
                        colors=buf["cols"], viewmats=buf["viewmats"], Ks=buf["Ks"], width=W, height=H,
                        near_plane=self.near, far_plane=self.far, sh_degree=None, backgrounds=buf["bg"],
                        render_mode="RGB+ED", packed=False)
                a = alphas[:, 0, ..., 0]
                rgb[s:e] = out[:, 0, ..., :3].clamp(0.0, 1.0)
                depth[s:e] = out[:, 0, ..., 3].masked_fill(a < self.alpha_threshold, float("nan"))
                alpha[s:e] = a
        return {"rgb": rgb, "depth": depth, "alpha": alpha}

    def to_json(self) -> dict:
        return {"camera": self.camera.to_json(), "gaussians": self.stats, "N_per_env": self.N, "chunk": self.chunk,
                "near": self.near, "far": self.far, "alpha_threshold": self.alpha_threshold,
                "background_rgb": self.bg_rgb.tolist(), "render_mode": "RGB+ED", "packed": False,
                "projection_cache": self.projection_cache, "eps2d": self.EPS2D, "tile_size": self.TILE}
