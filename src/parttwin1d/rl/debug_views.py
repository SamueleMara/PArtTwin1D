"""Crop / sweep debug images: the fixed ROI on a real frame and on full-resolution sim renders, and the policy
crops over the door sweep (open reference -> closed).

    python -m parttwin1d.rl.debug_views --episode assets/replay/final_red_fridge_episode_000000 --out runs/debug_views
    (--task-config configs/rl/red_fridge_task_two_cams.yaml: one set of images per policy camera)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    import torch
    from PIL import Image, ImageDraw

    from ..rendering.batched_renderer import BatchedGaussianRenderer
    from ..rendering.cameras import RenderCamera
    from ..rendering.cropped_camera import CropSpec, crop_resize_real
    from ..rendering.gsplat_backend import ArticulatedGaussianRenderer
    from ..tasks.close_fridge import DoorGeometry, load_task_bundle

    ap = argparse.ArgumentParser(prog="python -m parttwin1d.rl.debug_views", description=__doc__.splitlines()[0])
    ap.add_argument("--task-config", default="configs/rl/red_fridge_task.yaml")
    ap.add_argument("--episode", type=Path, default=None, help="converted episode with rgb/<camera>/frame_*.png")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("runs/debug_views"))
    a = ap.parse_args(argv)
    task, twin, _ = load_task_bundle(a.task_config)
    geo = DoorGeometry.from_task(task, twin.urdf)
    a.out.mkdir(parents=True, exist_ok=True)
    qs = np.linspace(task["q_open_reference"], task["q_closed"], a.steps)
    T = geo.T_world_moving(torch.tensor(qs, dtype=torch.float64, device="cuda")).float()
    ref = ArticulatedGaussianRenderer.from_config(twin)
    ref.bind_articulation([b.link for b in twin.links])
    for crop in CropSpec.views_from_task(task):  # every policy view; files suffixed with the camera name
        spec = next(c for c in twin.cameras if c.name == crop.camera)
        box = [crop.u0, crop.v0, crop.u0 + crop.w, crop.v0 + crop.h]
        full = RenderCamera.from_spec(spec)
        tiles = []
        for i, q in enumerate(qs):
            ref.update_from_link_poses({task["static_link"]: np.eye(4), task["moving_link"]: T[i].double().cpu().numpy()})
            img = Image.fromarray((ref.render(full).rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
            ImageDraw.Draw(img).rectangle(box, outline=(0, 255, 0), width=2)
            tiles.append(np.asarray(img.resize((320, 240))))
        Image.fromarray(np.concatenate(tiles, 1)).save(a.out / f"sweep_full_with_roi_{crop.camera}.png")
        br = BatchedGaussianRenderer(twin, crop.render_camera(spec), moving_link=task["moving_link"])
        crops = (br.render(T)["rgb"].cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(np.concatenate(list(crops), 1)).resize((84 * 3 * len(qs), 84 * 3), Image.NEAREST).save(
            a.out / f"sweep_crops_84_{crop.camera}.png")
        del br
        if a.episode is not None:
            p = a.episode / "rgb" / crop.camera / f"frame_{a.frame:06d}.png"
            real = Image.open(p).convert("RGB")
            r2 = real.copy()
            ImageDraw.Draw(r2).rectangle(box, outline=(0, 255, 0), width=2)
            r2.save(a.out / f"real_with_roi_{crop.camera}.png")
            rc = crop_resize_real(np.asarray(real), crop)
            Image.fromarray(np.concatenate([rc, crops[0]], 1)).resize((84 * 6, 84 * 3), Image.NEAREST).save(
                a.out / f"real_vs_sim_crop_{crop.camera}.png")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
