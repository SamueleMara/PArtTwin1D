"""Command-line entry points: ``parttwin {gui,web,render,inspect,doctor}``."""
from __future__ import annotations

import sys

COMMANDS = {"doctor": "doctor", "inspect": "inspect", "render": "render", "gui": "gui", "web": "web",
            "import-real": "import_real", "real-check": "real_check", "refit-background": "refit_background",
            "build-object": "build_object", "export-object": "export_object", "replay": "replay", "robot-branch": "robot_branch",
            "maniskill-gui": "gui"}  # alias kept for older notes


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print("usage: parttwin {gui,web,render,inspect,doctor,import-real,real-check,refit-background,build-object,export-object,replay,robot-branch} [options]\n"
              "  gui      DEFAULT: ManiSkill viewer — simulation, physics, robot, training env\n"
              "  web      browser splat viewer (viser): look at the Gaussians, render, export\n"
              "  doctor   environment + source provenance (--provenance)\n"
              "  inspect  field-by-field config/URDF/PLY diagnostics\n"
              "  render   offline kinematic joint sweep -> RGB/depth/alpha/metadata\n"
              "  import-real  config with the real Doosan + camera rig of a dataset episode\n"
              "  real-check   replay recorded EE poses, render from the real cameras, overlay on real RGB-D\n"
              "  replay       physics replay of a recorded demo, frames rendered from the real cameras next to the real RGB\n"
              "  robot-branch Doosan IK branch (shoulder/elbow/wrist) the real arm used, from the measured depth\n"
              "  build-object URDF + estimated physics for a RigEuler3DGS sim asset (visual + kinematics)\n"
              "  export-object realistic dynamics in a real object URDF + its USD (Isaac)\n"
              "  refit-background  re-calibrate a background capture's cameras onto the rig, re-fit its splats\n"
              "")
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    import importlib

    mod = importlib.import_module(f"parttwin1d.cli.{COMMANDS[argv[0]]}")
    return int(mod.main(argv[1:]) or 0)
