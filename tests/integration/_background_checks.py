"""Subprocess: background layer in the real configs, aligned with the real images. Prints RESULT_JSON."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from parttwin1d.config import load_config
from parttwin1d.config.schema import BACKGROUND_LINK, LinkBinding
from parttwin1d.rendering.cameras import RenderCamera
from parttwin1d.rendering.gaussians import load_scene
from parttwin1d.rendering.gsplat_backend import ArticulatedGaussianRenderer

cfg_path, episode = sys.argv[1], Path(sys.argv[2])
cfg = load_config(cfg_path)
out = {"has_background": cfg.background is not None}
from parttwin1d.assets.background import load_background_spec, place_background  # noqa: E402
from parttwin1d.cli.import_real import DEFAULT_BACKGROUND  # noqa: E402

_T, _rep = place_background(load_background_spec(DEFAULT_BACKGROUND), {c.name: c.T_world_camera for c in cfg.cameras})
out["placement"] = {"method": _rep["method"], "matches_config": float(np.abs(_T - cfg.background.T_world_ply).max()),
                    "cam_002_disagreement_m": _rep["checks"]["cam_002"]["placement_disagreement_m"],
                    "cam_002_disagreement_deg": _rep["checks"]["cam_002"]["placement_disagreement_deg"]}
full = ArticulatedGaussianRenderer.from_config(cfg)
out["full_links"] = list(full.link_names)
# background alone, at the config's placement, from the real rig cameras vs the real frame-0 images
bg = ArticulatedGaussianRenderer(load_scene([LinkBinding(BACKGROUND_LINK, cfg.background.ply, cfg.background.T_world_ply)]),
                                 static_links={BACKGROUND_LINK: np.eye(4)}, background=(0, 0, 0))
bg.update_from_link_poses({})


def edges(img):
    g = np.asarray(Image.fromarray(img).convert("L").filter(ImageFilter.GaussianBlur(1.5))).astype(float)
    gy, gx = np.gradient(g)
    return np.hypot(gx, gy)


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def shift(a, b):
    A, B = np.fft.fft2(a - a.mean()), np.fft.fft2(b - b.mean())
    c = np.fft.ifft2(A.conj() * B / (np.abs(A.conj() * B) + 1e-9)).real
    dy, dx = np.unravel_index(c.argmax(), c.shape)
    return [int(dy - c.shape[0] if dy > c.shape[0] // 2 else dy), int(dx - c.shape[1] if dx > c.shape[1] // 2 else dx)]


renders = {}
for c in cfg.cameras:
    r = bg.render(RenderCamera.from_spec(c))
    renders[c.name] = (r.rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
out["cams"] = {}
names = [c.name for c in cfg.cameras]
from scipy.ndimage import binary_dilation

for c in names:
    real = np.asarray(Image.open(episode / "rgb" / c / "frame_000000.png").convert("RGB"))
    # compare the static scene only: the object (dataset mask, dilated) is not in the background
    keep = ~binary_dilation(np.asarray(Image.open(episode / "mask" / c / "frame_000000.png").convert("L")) > 127,
                            iterations=15)
    er = edges(real) * keep
    out["cams"][c] = {"ncc": ncc(edges(renders[c]) * keep, er), "shift_px": shift(edges(renders[c]) * keep, er),
                      "ncc_wrong_camera": max(ncc(edges(renders[o]) * keep, er) for o in names if o != c)}
# visibility toggle: hiding the background leaves only the object
full.update_from_link_poses({b.link: cfg.T_world_root for b in cfg.links})
cam = RenderCamera.from_spec(cfg.cameras[1])
a_on = float(full.render(cam).alpha.mean())
full.set_link_visible(BACKGROUND_LINK, False)
a_off = float(full.render(cam).alpha.mean())
out["alpha_on_off"] = [a_on, a_off]
import os
if os.environ.get("PARTTWIN_BG_DUMP"):
    for k, v in renders.items():
        Image.fromarray(v).save(Path(os.environ["PARTTWIN_BG_DUMP"]) / f"bg_{k}.png")
if len(sys.argv) > 3:  # grounded config: the background's table passes through the object's lower surface
    from parttwin1d.assets.background import object_support_face, table_height

    face = object_support_face(cfg.urdf, cfg.T_world_root)
    sp = np.array(face["point"])
    table = table_height(cfg.background.ply, cfg.background.T_world_ply, sp[:2], radius=0.5,
                         z_range=(sp[2] - 0.15, sp[2] + 0.15))
    normal = np.array(table["normal"])
    point = np.array([*sp[:2], table["z"]])
    out["grounding"] = {"support_z": float(sp[2]), "table_z": table["z"],
                        "max_corner_distance_m": float(np.max(np.abs((np.array(face["corners"]) - point) @ normal))),
                        "normal_error_deg": float(np.degrees(np.arccos(np.clip(normal @ face["normal"], -1, 1))))}
print("RESULT_JSON " + json.dumps(out))
