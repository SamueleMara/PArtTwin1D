"""Build a simulation asset (two standard 3DGS PLYs + asset.yaml + URDF / USD / MJCF) from an articulated-3DGS
handoff (schema articulated3dgs.handoff/v1), with the shared exporter used by every producer.

    python -m parttwin1d.cli.build_asset --handoff H.json --output OUT_ROOT [--dynamics SPEC.yaml]
        [--registration REG.yaml] [--mode auto|required|visual_only] [--allow-diagnostic]

Physics (collision, mass / COM / inertia, joint stops, limits, damping, friction) comes ONLY from --dynamics, in the
physics-spec format of docs/SIM_ASSET_FORMAT.md; without it the asset is visual + kinematics only
(BLOCKED_MISSING_PHYSICS) and no simulator file is written. Exit 0 exported / reused, 2 input error, 3 validation.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path


def main(argv=None) -> int:
    from parttwin1d.assets.sim_export import ExportError, export_sim_asset
    from parttwin1d.assets.sim_export.handoff import HandoffError, load_handoff, verify_split_matches_handoff
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--handoff", required=True)
    ap.add_argument("--output", required=True, help="output root; the asset goes to <output>/<object_id>[...]")
    ap.add_argument("--dynamics", default=None, help="physics spec YAML (measured / identified physics only)")
    ap.add_argument("--registration", default=None)
    ap.add_argument("--mode", default="auto", choices=("auto", "required", "visual_only"))
    ap.add_argument("--allow-diagnostic", action="store_true",
                    help="accept handoffs with status ambiguous/diagnostic (asset flagged NOT_FOR_RESULTS)")
    ap.add_argument("--usd-python", default=None)
    ap.add_argument("--mujoco-python", default=None)
    ap.add_argument("--sapien-python", default=None)
    ap.add_argument("--revision", default=None)
    a = ap.parse_args(argv)
    allow = ("accepted", "ambiguous", "diagnostic") if a.allow_diagnostic else ("accepted",)
    with tempfile.TemporaryDirectory(prefix="parttwin-handoff-") as wd:
        try:
            inp = load_handoff(a.handoff, workdir=wd, allow_status=allow)
        except (HandoffError, FileNotFoundError, KeyError, json.JSONDecodeError) as e:
            print(f"handoff rejected: {e}", file=sys.stderr)
            return 2
        try:
            r = export_sim_asset(inp, physics_spec=a.dynamics, registration=a.registration, mode=a.mode,
                                 out_root=a.output, usd_python=a.usd_python, mujoco_python=a.mujoco_python,
                                 sapien_python=a.sapien_python, revision=a.revision,
                                 producer=inp.handoff["producer"])
        except ExportError as e:
            print(f"asset export failed: {e}", file=sys.stderr)
            return 3 if ("validation FAILED" in str(e) or "mode required" in str(e)) else 2
        check = verify_split_matches_handoff(inp, r.asset_root)
    side = Path(r.asset_root).with_name(Path(r.asset_root).name + ".handoff_verification.json")
    side.write_text(json.dumps(dict(handoff=str(Path(a.handoff).resolve()), producer=inp.handoff["producer"],
                                    handoff_status=inp.handoff["source"]["status"], T_Wc_P=inp.T_Wc_P.tolist(),
                                    joint_in_ply_frame=dict(axis=list(inp.joint.axis), point=inp.joint.point),
                                    visual_bitwise=check, asset_status=r.status, reused=r.reused), indent=2))
    print(json.dumps(dict(asset_dir=str(r.asset_root), status=r.status, missing=r.missing_inputs,
                          not_for_results=r.NOT_FOR_RESULTS, warnings=r.warnings), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
