"""Write a copy of a twin config with another background splat, then launch it (GUI or replay).

    python scripts/scene_with_background.py                         # red fridge + RigEuler two-cams background -> GUI
    python scripts/scene_with_background.py --launch replay [--frames 118 130] [--cameras cam_001 cam_002]
    python scripts/scene_with_background.py --config configs/real/black_box_estimated_doosan.yaml --launch none

The default background (assets/real_objects/background_static_rigeuler_two_cams: RigEuler/Graphdeco 3DGS,
30k it., on empty_cam_000/002 of background_two_full_views_20261130) is trained directly in robot base_link,
registered on the final rig's cam_001 (= every final_* episode's cam_001, 0 mm / 0 deg): placement identity.
The splatfacto model of the same views (background_static_gsplat_two_cams/point_cloud/point_cloud.ply, same
frame) is under-trained (grey, near-initial opacities); pass it with --background to compare. --ground additionally shifts it in z so
the table meets the object's floor (1st percentile of the static splats); the offset is printed either way.

Output: <config stem>_<tag>.yaml next to the config (tag = background folder name, --tag to change). Arguments
after the known ones go to the launched command (``parttwin gui`` or ``parttwin replay``).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
BG = ROOT / "assets/real_objects/background_static_rigeuler_two_cams/point_cloud/iteration_30000/point_cloud.ply"
OPAQUE = 0.1      # splatfacto opacities are low (median ~0.2): 0.1 keeps the surfaces, drops the haze
RING = 0.15       # table sampled in a ring this wide around the object footprint (m)


def read_ply(path: Path, keys=("x", "y", "z", "opacity")) -> np.ndarray:
    with open(path, "rb") as f:
        head = []
        while (line := f.readline().decode().strip()) != "end_header":
            head.append(line)
        n = int(next(h for h in head if h.startswith("element vertex")).split()[-1])
        props = [h.split()[-1] for h in head if h.startswith("property")]
        a = np.frombuffer(f.read(n * 4 * len(props)), dtype="<f4").reshape(n, len(props))
    return a[:, [props.index(k) for k in keys]]


def opaque_xyz(path: Path, T=np.eye(4)) -> np.ndarray:
    a = read_ply(path)
    p = a[1 / (1 + np.exp(-a[:, 3])) > OPAQUE, :3]
    return p @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]


def floor_offset(cfg: dict, cfg_dir: Path, bg: Path, T_bg: np.ndarray) -> tuple[float, float]:
    """(object floor z, table z next to it) in world."""
    link = cfg["links"]["static_link"]
    obj = opaque_xyz(cfg_dir / link["ply"], link["T_link_ply"])
    lo, hi = np.percentile(obj[:, :2], [5, 95], axis=0)
    floor = float(np.percentile(obj[:, 2], 1))
    b = opaque_xyz(bg, T_bg)
    near = np.all(b[:, :2] > lo - RING, 1) & np.all(b[:, :2] < hi + RING, 1) & (np.abs(b[:, 2] - floor) < 0.1)
    under = np.all(b[:, :2] > lo, 1) & np.all(b[:, :2] < hi, 1)
    z = b[near & ~under, 2]
    if len(z) < 100:
        raise SystemExit(f"too few background points around the object ({len(z)}): cannot measure the table")
    h, e = np.histogram(z, bins=int((z.max() - z.min()) / 0.002) + 1)
    return floor, float(e[h.argmax()] + (e[1] - e[0]) / 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=ROOT / "configs/real/red_fridge_estimated_doosan.yaml")
    ap.add_argument("--background", type=Path, default=BG, help="background 3DGS PLY, in robot base_link")
    ap.add_argument("--ground", action="store_true", help="shift the background in z: table on the object floor")
    ap.add_argument("--tag", default=None, help="output name suffix (default: background folder name)")
    ap.add_argument("--launch", choices=("gui", "replay", "none"), default="gui")
    ap.add_argument("--episode", type=Path, default=None,
                    help="replay episode (default assets/replay/<episode of the config>)")
    a, extra = ap.parse_known_args()

    cfg_path = a.config.resolve()
    bg = a.background.resolve()
    text = cfg_path.read_text()
    cfg = yaml.safe_load(text)
    tag = a.tag or next(p.name for p in bg.parents if p.name not in ("point_cloud", "export")
                        and not p.name.startswith("iteration"))
    out = cfg_path.with_name(f"{cfg_path.stem}_{tag}.yaml")

    floor, table = floor_offset(cfg, cfg_path.parent, bg, np.eye(4))
    dz = floor - table if a.ground else 0.0
    print(f"object floor z {floor * 1e3:+.1f} mm, background table z {table * 1e3:+.1f} mm "
          f"(object {(floor - table) * 1e3:+.1f} mm vs table) -> background dz {dz * 1e3:+.1f} mm"
          + ("" if a.ground else "  (--ground to apply)"))

    T = np.eye(4)
    T[2, 3] = dz
    rows = "\n".join(f"    - [{', '.join(f'{v:.12g}' for v in r)}]" for r in T)
    notes = (f"{tag}: trained in robot base_link (registered on the final rig cam_001), placement identity"
             + (f" + dz {dz * 1e3:+.1f} mm (table on the object floor)" if a.ground else ""))
    block = (f"background:\n  ply: {os.path.relpath(bg, out.parent)}\n  notes: {json.dumps(notes)}\n"
             f"  T_world_ply:\n{rows}\n")
    new, n = re.subn(r"^background:\n(?:(?:[ #].*)?\n)*", block, text, flags=re.M)
    if n != 1:
        raise SystemExit(f"{cfg_path}: expected one top-level 'background:' block, found {n}")
    head = (f"# {out.name}: written by scripts/scene_with_background.py from {cfg_path.name}; only the background\n"
            f"# differs ({os.path.relpath(bg, ROOT)}, dz {dz * 1e3:+.1f} mm).\n")
    assert np.allclose(yaml.safe_load(new)["background"]["T_world_ply"], T, atol=1e-9)
    out.write_text(head + new)
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")

    if a.launch == "none":
        return 0
    cmd = [sys.executable, "-m", "parttwin1d.cli", a.launch, "--config", str(out)]
    if a.launch == "replay":
        ep = a.episode or ROOT / "assets/replay" / re.sub(r"^real_rig_|_estimated$", "", cfg["object_name"])
        cmd += ["--episode", str(ep)]
        if "--out" not in extra:
            span = (f"f{int(extra[extra.index('--frames') + 1]):03d}-{int(extra[extra.index('--frames') + 2]):03d}"
                    if "--frames" in extra else "all")
            cmd += ["--out", str(ROOT / "outputs/replay" / f"{ep.name}_{tag}_{span}")]
    cmd += extra
    print("$", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
