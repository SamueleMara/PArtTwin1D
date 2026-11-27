"""Shared articulated-3DGS simulation-asset exporter (two Graphdeco 3DGS PLYs + canonical asset.yaml + URDF / USD /
MJCF), consumed by every producer through the versioned handoff (``handoff.py``, schema articulated3dgs.handoff/v1).

Origin: RigEuler3DGS ``recovery/sim_asset_export`` (b1ec149 on phase5-sim-asset-export), moved here so ForceArtGS and
RigEuler3DGS share one exporter. Nothing here imports ManiSkill, Isaac Sim or MuJoCo: the engines run in their own
interpreters (subprocess) for writing USD and for validation.
"""
from .export import MODES, ExportError, ExportResult, export_sim_asset, preflight_required  # noqa: F401
