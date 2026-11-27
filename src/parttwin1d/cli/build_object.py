"""``parttwin build-object``: URDF + physics provenance for a RigEuler3DGS sim asset (estimated physics).

    parttwin build-object --asset <.../sim_assets/<obj>/final_<obj>_episode_000000> --out examples/real/<obj>_ep0
"""
from __future__ import annotations

import argparse


def main(argv=None) -> int:
    from ..assets.object_model import build

    ap = argparse.ArgumentParser(prog="parttwin build-object", description=__doc__.splitlines()[0])
    ap.add_argument("--asset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--measurements", default=None,
                    help="episode measurements.npz: calibrate contact (grow the part box to the recorded tool path)")
    a = ap.parse_args(argv)
    r = build(a.asset, a.out, a.name, measurements=a.measurements)
    s = r["assumptions"]
    print(f"wrote {a.out}/model.urdf: {r['kinematics']['type']} limits {[round(x, 3) for x in s['limits']['value']]} "
          f"(closed {s['closed_stop']['value']:.3f}), moving {s['moving_mass_kg']['value']:.2f} kg box "
          f"{[round(x, 3) for x in s['moving_box']['size']]}, body {[round(x, 3) for x in s['body']['size']]} open "
          f"{s['body']['open_face']}, friction {s['friction']['value']:.3g} {s['friction']['unit']}; contact "
          f"pad={s['contact_calibration'].get('applied')} {s['contact_calibration'].get('reason', '')}")
    return 0
