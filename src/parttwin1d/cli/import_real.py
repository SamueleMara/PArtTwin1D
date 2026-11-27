"""``parttwin import-real``: twin config with the real Doosan rig of a dataset episode.

Reads ``<episode>/metadata/cameras.json`` (+ ``robot_tool.json`` and the episode's
``measurements.npz``) and writes a config whose world is the robot ``base_link``:

* robot  ``doosan_m0609_<tool>`` at T_world_base = identity, initial_qpos = IK of the
  first recorded EE pose (so the GUI opens with the arm where the recording starts);
* cameras  the real rig, exact rectified K and OpenCV c2w, calibration status kept;
* object  a stand-in twin (default: the hinged-box fixture placed in the recorded
  workspace) — the real objects have no URDF/per-link splats in this repository yet.

    parttwin import-real --episode <real/final_red_fridge_episode_000000> --out configs/real/final_rig_doosan.yaml
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from ..assets.real_rig import load_episode, load_rig

REPO = Path(__file__).resolve().parents[3]
DEFAULT_BACKGROUND = REPO / "configs" / "real" / "backgrounds" / "static_bg_dual_cam0_cam2_20261123_153949.yaml"
FIXTURE = REPO / "examples" / "hinged_box"
# Hinged box yawed +90 deg (door faces the robot, opens away from it), placed on the real
# fridge of final_red_fridge_episode_000000: its object-mask depth pixels (3 cameras,
# frame 0) back-projected to base_link span x [-0.85, -0.51], y [0.03, 0.61],
# z [-0.03, 0.44] m (1st-99th pct). Door plane at x = -0.52, door y [0.10, 0.58], bottom
# rail on the table (z ~ -0.03). The fixture is taller (0.68 m) than the fridge.
STANDIN_T_WORLD_ROOT = [[0, -1, 0, -0.52], [1, 0, 0, 0.07], [0, 0, 1, -0.015], [0, 0, 0, 1]]


def _mat(M, ind="      "):
    return "\n".join(f"{ind}- [{', '.join(repr(round(float(x), 12)) for x in row)}]" for row in M)


def _initial_q(object_asset, spec) -> float:
    import csv

    rows = list(csv.DictReader(open(Path(object_asset) / spec["joint"]["trajectory"])))
    return float(rows[0]["q"])


def _object_block(out, rel, object_urdf, object_asset):
    """URDF + per-link splats: the hinged-box stand-in, or a real RigEuler3DGS sim asset."""
    if object_urdf is None:
        return (f"""urdf: {rel(FIXTURE / 'model.urdf')}
fixed_base: true
T_world_root:
{_mat(STANDIN_T_WORLD_ROOT, '  ')}
links:
  base_link:
    ply: {rel(FIXTURE / 'base.ply')}
    T_link_ply:
{_mat(np.eye(4))}
  door_link:
    ply: {rel(FIXTURE / 'door.ply')}
    T_link_ply:
{_mat([[1, 0, 0, 0.265], [0, 0, -1, 0.0], [0, 1, 0, 0.34], [0, 0, 0, 1]])}
initial_q:
  door_hinge: 0.0
""", "STAND-IN (hinged-box fixture placed on the fridge) - not the recorded object")
    import yaml

    spec = yaml.safe_load((Path(object_asset) / "asset.yaml").read_text())
    if spec["frames"]["world_gauge"] != "capture_world":
        raise ValueError(f"{object_asset}: expected world_gauge capture_world")
    if not np.allclose(spec["frames"]["T_world_root"], np.eye(4)):
        raise ValueError(f"{object_asset}: expected T_world_root = identity")
    def ply(lk):  # the model folder's own copy (export-object) when present, else the asset's
        local = Path(object_urdf).resolve().parent / lk["visual_ply"]
        return rel(local) if local.is_file() else Path(object_asset).resolve() / lk["visual_ply"]

    links = "\n".join(f"""  {name}:
    ply: {ply(lk)}
    T_link_ply:
{_mat(lk['T_link_ply'])}""" for name, lk in spec["links"].items())
    jn = spec["joint"]["name"]
    return (f"""urdf: {rel(Path(object_urdf).resolve())}
fixed_base: true
# asset capture world = robot base_link (rig cameras), so the root pose is identity
T_world_root:
{_mat(np.eye(4), '  ')}
links:
{links}
initial_q:
  {jn}: {_initial_q(object_asset, spec)}   # state at the start of the recording (first trajectory frame)
""", f"{spec['asset_name']} (RigEuler3DGS sim asset {Path(object_asset).resolve()}, URDF {Path(object_urdf).resolve()})")


def _background_block(rel, background, rig_cameras, ground_urdf=None):
    """`background:` config block + header lines (placement through the mapped camera)."""
    if background is None:
        return "", ["#   background        none"]
    from ..assets.background import load_background_spec, place_background

    spec = load_background_spec(background)
    T, rep = place_background(spec, rig_cameras)
    T_place = T.copy()
    ground = None
    if ground_urdf is not None:
        from ..assets.background import ground_on_object

        T, ground = ground_on_object(spec.ply, T, ground_urdf)
    chk = "; ".join(f"{k} pose relative to the anchor differs from the capture's by "
                    f"{v['camera_position_change_m'] * 1e3:.1f} mm / {v['camera_rotation_change_deg']:.2f} deg"
                    for k, v in rep["checks"].items())
    head = [f"#   background        {spec.ply}",
            f"#                     spec {spec.source}",
            f"#                     camera map (capture -> rig) {rep['camera_map']}, anchor rig {rep['anchor']}",
            f"#                     placement {rep['method']}: t {np.round(T_place[:3, 3] * 1e3, 1).tolist()} mm, "
            f"rot {rep['T_world_bg_rotation_deg']:.3f} deg; {chk}"]
    if ground is not None:
        head.append(f"#                     background aligned to fixed object floor: table {ground['table_before']['z'] * 1e3:.1f} mm -> "
                    f"object lower surface {ground['object_support_point'][2] * 1e3:.1f} mm (dz "
                    f"{ground['dz_m'] * 1e3:+.1f} mm, residual {ground['residual_m'] * 1e3:.2f} mm, table tilt "
                    f"{ground['table_before']['tilt_deg']:.2f} deg; background rotation {ground['rotation_deg']:.3f} deg)")
    if "warning" in rep:
        head.append(f"#                     WARNING {rep['warning']}")
    block = f"""background:
  ply: {rel(spec.ply)}
  notes: static room splats, placement {rep['method']} (anchor {rep['anchor']} = capture {rep['background_name_of_anchor']}){f"; fixed object floor alignment, dz at support {ground['dz_m'] * 1e3:+.1f} mm, background rotation {ground['rotation_deg']:.3f} deg" if ground else ""}
  T_world_ply:
{_mat(T, '    ')}
"""
    return block, head


def build_config_text(episode_dir, out_path, measurements_dir=None, object_urdf=None,
                      object_asset=None, background=DEFAULT_BACKGROUND, ground_background=False) -> tuple[str, dict]:
    from ..robots.doosan import TOOLS, ik_ee_trajectory

    ep = Path(episode_dir)
    rig = load_rig(ep / "metadata" / "cameras.json")
    epi = load_episode(ep, measurements_dir)
    tool = (epi["tool"] or {}).get("tool")
    if tool not in TOOLS or tool is None:
        raise ValueError(f"{ep}: robot_tool.json tool {tool!r} is not a calibrated tool {sorted(t for t in TOOLS if t)}")
    if (epi["tool"] or {}).get("recorded_pose_frame") != "ee":
        raise ValueError(f"{ep}: expected recorded_pose_frame 'ee'")
    tz = float(np.asarray(epi["tool"]["T_ee_tcp"])[2, 3])
    if abs(tz - TOOLS[tool]["z"]) > 1e-9:
        raise ValueError(f"{ep}: T_ee_tcp z {tz} != registered {tool} {TOOLS[tool]['z']}")
    q, perr, rerr, ok = ik_ee_trajectory(epi["ee_position_m"][:1], epi["ee_rotvec_rad"][:1], tool)
    if not (ok[0] and perr[0] < 1e-4 and rerr[0] < 1e-4):
        raise RuntimeError(f"IK of first recorded pose did not converge ({perr[0]*1e3:.3f} mm, {np.degrees(rerr[0]):.4f} deg)")
    out = Path(out_path).resolve()
    rel = lambda p: os.path.relpath(p, out.parent)  # noqa: E731
    if (object_urdf is None) != (object_asset is None):
        raise ValueError("--object-urdf and --object-asset go together")
    obj_block, obj_note = _object_block(out, rel, object_urdf, object_asset)
    bg_block, bg_head = _background_block(rel, background,
                                          {c["name"]: np.asarray(c["T_world_camera"]) for c in rig["cameras"]},
                                          ground_urdf=object_urdf if ground_background else None)
    bg_head = "\n".join(bg_head)
    prov = rig["provenance"]
    cams = "\n".join(
        f"  - name: {c['name']}\n    width: {c['width']}\n    height: {c['height']}\n"
        f"    K: [[{c['K'][0][0]!r}, 0.0, {c['K'][0][2]!r}], [0.0, {c['K'][1][1]!r}, {c['K'][1][2]!r}], [0.0, 0.0, 1.0]]\n"
        f"    notes: source camera {c['source_camera_name']}\n"
        f"    T_world_camera:\n{_mat(c['T_world_camera'])}" for c in rig["cameras"])
    text = f"""# GENERATED by `parttwin import-real` — do not edit by hand, re-run the importer.
# Real acquisition rig of {ep.name}: world = robot base_link.
#   cameras.json      {prov['cameras_json']}
#   cameras sha256    {prov['sha256']}
#   calibration       {prov['calibration_status']} (source: {prov['source_calibration_status']})
#   registration      {prov['registration_status']}, independently validated: {prov['registration_independently_validated']}
#   measurements      {epi['measurements']}  sha256 {epi['sha256']}
#   tool              {tool}: T_ee_tcp z = {tz} m (robot_tool.json)
#   object            {obj_note}
{bg_head}
schema_version: 1
object_name: real_rig_{ep.name}
notes: >-
  Real Doosan M0609 + {tool} and the real 3-camera rig of {ep.name}. Camera
  registration status {prov['calibration_status']}. Object: {obj_note}.
{obj_block}{bg_block}robot:
  uid: doosan_m0609_{tool}
  notes: IK (pinocchio, FK-checked {perr[0]*1e3:.4f} mm / {np.degrees(rerr[0]):.5f} deg) of the first recorded EE pose
  T_world_base:
{_mat(np.eye(4), '    ')}
  control_mode: pd_joint_pos
  initial_qpos: [{', '.join(repr(round(float(x), 9)) for x in q[0])}]
cameras:
{cams}
render:
  background_rgb: [1.0, 1.0, 1.0]
  sh_degree: -1
  near_plane: 0.01
  far_plane: 100.0
  alpha_threshold: 0.01
sim:
  backend: physx_cpu
  sim_freq: 500
  control_freq: 50
"""
    return text, {"rig": rig, "episode": epi, "q0": q[0], "tool": tool}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="parttwin import-real", description=__doc__.splitlines()[0])
    ap.add_argument("--episode", required=True, help="real dataset episode dir (contains metadata/cameras.json)")
    ap.add_argument("--measurements", default=None,
                    help="dir with measurements.npz (default: <episode>/../../real_robot_measurements/<name>)")
    ap.add_argument("--out", required=True, help="config YAML to write")
    ap.add_argument("--object-urdf", default=None, help="URDF of the real object (with physics)")
    ap.add_argument("--object-asset", default=None,
                    help="RigEuler3DGS sim asset dir (asset.yaml + visual/*.ply); default: hinged-box stand-in")
    ap.add_argument("--background", default=str(DEFAULT_BACKGROUND),
                    help="background spec YAML (camera map + asset), or 'none' (default: %(default)s)")
    ap.add_argument("--ground-background", action="store_true",
                    help="with a real object standing directly on the table: align the background table plane so its "
                         "table passes through the object's lower surface (not for objects on a pedestal)")
    a = ap.parse_args(argv)
    bg = None if a.background.lower() == "none" else a.background
    text, info = build_config_text(a.episode, a.out, a.measurements, a.object_urdf, a.object_asset, bg,
                                   ground_background=a.ground_background)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    from ..config import load_config

    cfg = load_config(out)  # schema + file validation of what was written
    print(f"wrote {out}: robot {cfg.robot.uid}, cameras {[c.name for c in cfg.cameras]}, "
          f"calibration {info['rig']['provenance']['calibration_status']}")
    return 0
