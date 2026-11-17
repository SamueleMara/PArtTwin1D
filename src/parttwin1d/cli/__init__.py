"""Command-line entry points: ``parttwin {gui,web,render,inspect,doctor}``."""
from __future__ import annotations

import sys

COMMANDS = {"doctor": "doctor", "inspect": "inspect", "render": "render", "gui": "gui", "web": "web",
            "maniskill-gui": "gui"}  # alias kept for older notes


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print("usage: parttwin {gui,web,render,inspect,doctor} [options]\n"
              "  gui      DEFAULT: ManiSkill viewer — simulation, physics, robot, training env\n"
              "  web      browser splat viewer (viser): look at the Gaussians, render, export\n"
              "  doctor   environment + source provenance (--provenance)\n"
              "  inspect  field-by-field config/URDF/PLY diagnostics\n"
              "  render   offline kinematic joint sweep -> RGB/depth/alpha/metadata\n"
              "")
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    import importlib

    mod = importlib.import_module(f"parttwin1d.cli.{COMMANDS[argv[0]]}")
    return int(mod.main(argv[1:]) or 0)
