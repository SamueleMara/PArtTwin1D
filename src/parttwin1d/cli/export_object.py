"""``parttwin export-object``: URDF (realistic dynamics) + USD of a real object, from its scene config.

    parttwin export-object --config configs/real/<obj>_doosan.yaml [--dynamics examples/real/dynamics.yaml]

--dynamics sets mass / inertia / joint friction / damping in the config's URDF (entry <obj> of the file, <obj> =
the URDF folder name without _ep0; kinematics and limits unchanged). The URDF folder is made self-contained
(visual/*.ply, joint_trajectory.csv, object.yaml) and model.usd is written there with relative paths (needs usd-core).
"""
from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path


def main(argv=None) -> int:
    import yaml

    from ..assets.object_export import apply_dynamics, bundle, gravity_torque, usd_payload, write_usd

    ap = argparse.ArgumentParser(prog="parttwin export-object", description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--dynamics", default=None)
    a = ap.parse_args(argv)
    cfg_path = Path(a.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text())
    urdf = (cfg_path.parent / cfg["urdf"]).resolve()
    key = urdf.parent.name.removesuffix("_ep0")
    if a.dynamics:
        spec = yaml.safe_load(Path(a.dynamics).read_text())[key]
        r = apply_dynamics(urdf.parent, spec, source=str(Path(a.dynamics)))
        f, d = r["joint_friction"], r["joint_damping"]
        ms = ", ".join("%s %g kg (was %.3g)" % (k, v["kg"], v["was_kg"]) for k, v in r["masses"].items())
        print(f"{key}: masses {ms}; "
              f"friction {f['value']:.4g} {f['unit']} (was {f['was']:.4g}), damping {d['value']:.4g} {d['unit']} "
              f"(was {d['was']:.4g})" + (f", lever {r['lever_m']} m" if r["lever_m"] else ""))
    robot = ET.parse(urdf).getroot()
    q0 = float(next(iter((cfg.get("initial_q") or {0: 0.0}).values())))
    j = next(x for x in robot.findall("joint") if x.get("type") in ("revolute", "prismatic"))
    lo, hi = float(j.find("limit").get("lower")), float(j.find("limit").get("upper"))
    F = float(j.find("dynamics").get("friction", 0))
    tg = [abs(gravity_torque(robot, q)) for q in [lo + (hi - lo) * i / 50 for i in range(51)]]
    t0 = gravity_torque(robot, q0)
    gravity = (cfg.get("sim") or {}).get("object_gravity", True)
    rest = ("no gravity on the object (sim.object_gravity false)" if not gravity else "holds" if abs(t0) <= F + 1e-9 else "rests on its stop" if (q0 >= hi - 0.01 and t0 > 0) or (q0 <= lo + 0.01 and t0 < 0)
            else "MOVES")
    print(f"{key}: gravity load at the start q0={q0:.3f}: {t0:+.3g}, max |.| over the limits {max(tg):.3g} vs friction "
          f"{F:.3g} -> {rest} at q0")
    links = bundle(urdf.parent, cfg, cfg_path.parent)
    out = urdf.with_name("model.usd")
    rb = write_usd(usd_payload(urdf, {k: dict(v, ply=f"./{v['ply']}") for k, v in links.items()},
                               cfg.get("T_world_root", [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
                               object_gravity=gravity), out)
    jt = rb["joints"][j.get("name")]
    k = 180 / math.pi if j.get("type") == "revolute" else 1.0
    assert abs(jt["lower"] - lo * k) < 1e-3 and abs(jt["upper"] - hi * k) < 1e-3, jt
    print(f"wrote {out}: {jt['type']} limits [{jt['lower']:.3f}, {jt['upper']:.3f}] "
          f"{'deg' if k != 1 else 'm'}, {len(rb['collisions'])} collision prims, links "
          + ", ".join(f"{n} {v['mass']:g} kg" for n, v in rb["links"].items()))
    return 0
