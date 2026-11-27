"""Producer-independent articulated-3DGS handoff, schema ``articulated3dgs.handoff/v1``.

A producer (ForceArtGS G7, RigEuler3DGS Phase 5) writes ``articulated_3dgs_handoff.json`` plus two STANDARD Graphdeco
3DGS PLYs (static, moving), a frame map and a lineage sidecar. ``load_handoff`` validates it (unknown keys rejected,
hashes checked, SE(3) checked, anchor q exactly 0, one q per original frame in chronological order) and returns the
input object of the shared exporter (``export.export_sim_asset``). Physics is NOT part of the handoff.

Frames: ``Wc`` is the producer's calibrated capture world. Each part PLY is stored in its own frame ``P`` with
``T_Wc_P`` (the two must be equal: one canonical Gaussian frame). The shared exporter works in that PLY frame, so the
joint is expressed there exactly: u_P = R_P_Wc u_Wc, o_P = T_P_Wc o_Wc, q unchanged (rigid map, no scale).
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

SCHEMA = "articulated3dgs.handoff/v1"
STATUSES = ("accepted", "ambiguous", "invalid", "diagnostic")
TOP_KEYS = {"schema", "object_id", "producer", "source", "joint", "frames", "parts", "validation"}
SOURCE_KEYS = {"run_dir", "git_sha", "config_sha256", "joint_fingerprint", "gaussian_fingerprint", "acquisition_world",
               "coordinate_units", "gaussian_parameter_space", "canonical_anchor_original_frame",
               "canonical_anchor_timestamp_s", "candidate_id", "status", "notes"}
JOINT_KEYS = {"type", "axis_Wc", "origin_Wc", "q_anchor", "q_unit", "q_observed_range", "reference_frame",
              "uncertainty", "selection_status"}
PART_KEYS = {"ply", "ply_sha256", "T_Wc_P", "immutable_gaussian_fields", "membership", "lineage", "n_gaussians"}
VALIDATION_KEYS = {"joint_frozen_during_final_gaussian_training", "joint_unchanged_proof", "reliable_metric_scale",
                   "heldout_render_checked", "frame_equivalence_checked", "hard_membership", "soft_render_gap"}


class HandoffError(ValueError):
    pass


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _keys(d, allowed, where, required=None):
    if not isinstance(d, dict):
        raise HandoffError(f"{where} must be a mapping")
    unknown = set(d) - set(allowed)
    if unknown:
        raise HandoffError(f"{where}: unknown keys {sorted(unknown)}")
    missing = set(required if required is not None else allowed) - set(d)
    if missing:
        raise HandoffError(f"{where}: missing keys {sorted(missing)}")


def _se3(T, where):
    T = np.asarray(T, float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or np.abs(T[3] - [0, 0, 0, 1]).max() > 1e-12:
        raise HandoffError(f"{where} is not a 4x4 homogeneous matrix")
    R = T[:3, :3]
    if np.abs(R.T @ R - np.eye(3)).max() > 1e-9 or abs(np.linalg.det(R) - 1) > 1e-9:
        raise HandoffError(f"{where} is not a proper rigid transform (no scale allowed)")
    return T


def _rot(u, q):
    u = np.asarray(u, float)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


@dataclass(frozen=True)
class HandoffJoint:
    """Kinematic joint in the PLY frame, same interface as the exporter's reference joint."""
    type: str
    axis: tuple
    point: tuple | None
    frames: tuple            # original frames, chronological (= processing order for this producer)
    q: tuple
    posterior_sd_q: tuple
    direction: str
    geometry_file: str
    trajectory_file: str
    geometry_sha256: str
    trajectory_sha256: str

    @property
    def anchor_frame(self) -> int:
        return int(self.frames[int(np.flatnonzero(np.asarray(self.q) == 0.0)[0])])

    def q_of(self, original_frame: int) -> float:
        try:
            return float(self.q[self.frames.index(int(original_frame))])
        except ValueError:
            raise HandoffError(f"original frame {original_frame} not in the handoff frame map") from None

    def transform(self, original_frame: int):
        q = self.q_of(original_frame)
        e = np.asarray(self.axis, float)
        if self.type == "prismatic":
            return np.eye(3), q * e
        Q = _rot(e, q)
        return Q, (np.eye(3) - Q) @ np.asarray(self.point, float)

    def chronological(self):
        o = np.argsort(self.frames)
        return np.asarray(self.frames)[o], np.asarray(self.q)[o]


@dataclass
class HandoffInputs:
    phase5_dir: Path                 # name kept for the shared exporter: the handoff directory
    scene: str
    direction: str
    completion: dict
    completion_source: str
    complete_sha256: str | None
    setup: dict
    joint: HandoffJoint
    ply_path: Path                   # combined articulated PLY built from the two standard PLYs (temporary)
    ply_sha256: str
    part_id: np.ndarray
    xyz: np.ndarray
    lineage: dict
    ply_joint: dict
    trajectory: dict
    appearance: dict | None
    unresolved_originals: dict | None
    not_for_results: bool
    handoff: dict = field(default_factory=dict)
    part_sources: dict = field(default_factory=dict)
    T_Wc_P: np.ndarray | None = None
    warnings: list = field(default_factory=list)


def _read_standard_ply(path):
    ply = PlyData.read(str(path))
    if [e.name for e in ply.elements] != ["vertex"]:
        raise HandoffError(f"{path}: a standard 3DGS PLY has exactly one 'vertex' element")
    return ply["vertex"].data


def load_handoff(handoff_path, workdir=None, allow_status=("accepted",)) -> HandoffInputs:
    hp = Path(handoff_path).resolve()
    base = hp.parent
    h = json.loads(hp.read_text())
    _keys(h, TOP_KEYS, "handoff")
    if h["schema"] != SCHEMA:
        raise HandoffError(f"unsupported handoff schema {h['schema']!r}")
    src, jt, fr, parts, val = h["source"], h["joint"], h["frames"], h["parts"], h["validation"]
    _keys(src, SOURCE_KEYS, "source", required=SOURCE_KEYS - {"notes"})
    _keys(jt, JOINT_KEYS, "joint")
    _keys(fr, {"file", "one_shared_q_per_original_frame"}, "frames")
    _keys(val, VALIDATION_KEYS, "validation", required=VALIDATION_KEYS - {"soft_render_gap"})
    if src["status"] not in STATUSES:
        raise HandoffError(f"source.status {src['status']!r} not in {STATUSES}")
    if src["status"] not in allow_status:
        raise HandoffError(f"handoff status is {src['status']!r}; allowed here: {allow_status}")
    if src["coordinate_units"] != "m_rad_s":
        raise HandoffError("coordinate_units must be m_rad_s (metric)")
    if not val["reliable_metric_scale"]:
        raise HandoffError("producer does not certify a reliable metric scale")
    if not val["hard_membership"]:
        raise HandoffError("parts are not hard memberships: the strict two-PLY export is impossible (spec 4.3)")
    if not val["joint_frozen_during_final_gaussian_training"]:
        raise HandoffError("joint was not frozen during final Gaussian training")
    kind = jt["type"]
    if kind not in ("revolute", "prismatic"):
        raise HandoffError(f"joint.type {kind!r}: no silent default; revolute or prismatic only")
    if jt["selection_status"] not in ("accepted", "diagnostic") or (jt["selection_status"] == "diagnostic"
                                                                    and src["status"] == "accepted"):
        raise HandoffError("joint selection_status inconsistent with the handoff status")
    u = np.asarray(jt["axis_Wc"], float)
    if u.shape != (3,) or abs(np.linalg.norm(u) - 1) > 1e-9:
        raise HandoffError("joint.axis_Wc must be a unit 3-vector")
    if kind == "revolute":
        o = np.asarray(jt["origin_Wc"], float)
        if o.shape != (3,) or not np.isfinite(o).all():
            raise HandoffError("revolute joint needs a finite origin_Wc")
    elif jt["origin_Wc"] is not None:
        raise HandoffError("prismatic joint must have origin_Wc = null (no fictitious pivot)")
    if jt["q_anchor"] != 0.0 or jt["q_unit"] != ("rad" if kind == "revolute" else "m"):
        raise HandoffError("q_anchor must be exactly 0 and q_unit rad (R) / m (P)")
    if not fr["one_shared_q_per_original_frame"]:
        raise HandoffError("one shared q per original frame is required")

    # ---- frame map
    fm_path = base / fr["file"]
    fm = json.loads(fm_path.read_text())
    rows = fm["rows"]
    f = np.array([r["original_frame"] for r in rows], np.int64)
    q = np.array([r["q"] for r in rows], float)
    sd = np.array([np.nan if r.get("q_uncertainty") is None else r["q_uncertainty"] for r in rows], float)
    ts = np.array([r["timestamp_s"] for r in rows], float)
    if len(f) < 2 or np.any(np.diff(f) <= 0) or np.any(np.diff(ts) <= 0):
        raise HandoffError("frame map must be strictly increasing in original frame and timestamp (chronological)")
    if not np.isfinite(q).all():
        raise HandoffError("non-finite q in the frame map")
    anchor = int(src["canonical_anchor_original_frame"])
    if anchor not in f.tolist() or q[f.tolist().index(anchor)] != 0.0:
        raise HandoffError("anchor original frame missing or its q is not exactly 0")
    if [float(np.min(q)), float(np.max(q))] != [float(x) for x in jt["q_observed_range"]]:
        raise HandoffError("q_observed_range disagrees with the frame map")
    if str(src["joint_fingerprint"]) != hashlib.sha256(fm_path.read_bytes() + json.dumps(jt, sort_keys=True).encode()).hexdigest():
        raise HandoffError("joint fingerprint does not match the frame map + joint block (edited after export?)")

    # ---- parts: two standard PLYs in one common frame
    _keys(parts, {"static", "moving"}, "parts")
    data, T_list, srcs = {}, [], {}
    for name in ("static", "moving"):
        p = parts[name]
        _keys(p, PART_KEYS, f"parts.{name}")
        if p["membership"] != "hard":
            raise HandoffError(f"parts.{name}.membership must be hard")
        path = base / p["ply"]
        if _sha(path) != p["ply_sha256"]:
            raise HandoffError(f"{path}: sha256 differs from the handoff")
        data[name] = _read_standard_ply(path)
        if len(data[name]) != int(p["n_gaussians"]) or len(data[name]) == 0:
            raise HandoffError(f"parts.{name}: row count mismatch or empty part")
        T_list.append(_se3(p["T_Wc_P"], f"parts.{name}.T_Wc_P"))
        srcs[name] = dict(path=str(path), sha256=p["ply_sha256"], n=len(data[name]))
    if np.abs(T_list[0] - T_list[1]).max() > 1e-12:
        raise HandoffError("static and moving PLYs must share one canonical frame (equal T_Wc_P)")
    if data["static"].dtype != data["moving"].dtype:
        raise HandoffError("static and moving PLYs have different vertex layouts")
    T_Wc_P = T_list[0]
    T_P_Wc = np.linalg.inv(T_Wc_P)
    axis_P = T_P_Wc[:3, :3] @ u
    point_P = None if kind == "prismatic" else (T_P_Wc @ np.r_[o, 1.0])[:3]

    # ---- combined articulated PLY (temporary; the shared exporter splits it back and proves the round trip)
    wd = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="handoff-"))
    wd.mkdir(parents=True, exist_ok=True)
    v = np.concatenate([data["static"], data["moving"]])
    n0, n1 = len(data["static"]), len(data["moving"])
    part = np.r_[np.zeros(n0, np.uint8), np.ones(n1, np.uint8)]
    lin_path = base / parts["static"]["lineage"]
    if parts["moving"]["lineage"] != parts["static"]["lineage"]:
        raise HandoffError("one lineage sidecar must cover both parts")
    L = np.load(lin_path)
    uid = np.r_[L["static_gaussian_uid"], L["moving_gaussian_uid"]].astype(np.int64)
    par = np.r_[L["static_parent_uid"], L["moving_parent_uid"]].astype(np.int64)
    unres = np.r_[L["static_unresolved"], L["moving_unresolved"]].astype(np.uint8)
    if len(uid) != n0 + n1 or len(np.unique(uid)) != len(uid):
        raise HandoffError("lineage UIDs missing or duplicated")
    extra = [("part_id", "u1"), ("gaussian_uid", "i4"), ("original_id", "i4"), ("parent_uid", "i4"),
             ("provenance", "u1"), ("unresolved", "u1")]
    vd = np.empty(n0 + n1, dtype=list(v.dtype.descr) + extra)
    for k in v.dtype.names:
        vd[k] = v[k]
    vd["part_id"], vd["gaussian_uid"], vd["original_id"] = part, uid, uid
    vd["parent_uid"], vd["provenance"], vd["unresolved"] = par, 0, unres
    xyz = np.stack([np.asarray(vd[k], np.float64) for k in ("x", "y", "z")], 1)
    rev = kind == "revolute"
    origin = point_P if rev else xyz[part == 1].mean(0)
    jd = np.empty(1, dtype=[("type", "u1"), ("parent_part", "u1"), ("child_part", "u1"), ("axis_x", "f8"),
                            ("axis_y", "f8"), ("axis_z", "f8"), ("origin_x", "f8"), ("origin_y", "f8"),
                            ("origin_z", "f8"), ("origin_defined", "u1"), ("q_min", "f8"), ("q_max", "f8"),
                            ("q_canonical", "f8"), ("anchor_frame", "i4")])
    jd[0] = (int(rev), 0, 1, *axis_P, *origin, int(rev), q.min(), q.max(), 0.0, anchor)
    st = np.empty(len(f), dtype=[("frame", "i4"), ("q", "f8"), ("posterior_sd_q", "f8")])
    st["frame"], st["q"], st["posterior_sd_q"] = f.astype(np.int32), q, sd
    comb = wd / "combined_articulated.ply"
    PlyData([PlyElement.describe(vd, "vertex"), PlyElement.describe(jd, "joint"),
             PlyElement.describe(st, "joint_state")],
            comments=[f"temporary combined view of handoff {hp.name}; not an output"]).write(str(comb))
    pj = {k: (float(jd[0][k]) if jd.dtype[k].kind == "f" else int(jd[0][k])) for k in jd.dtype.names}
    joint = HandoffJoint(type=kind, axis=tuple(float(x) for x in axis_P),
                         point=None if not rev else tuple(float(x) for x in point_P),
                         frames=tuple(int(x) for x in f), q=tuple(float(x) for x in q),
                         posterior_sd_q=tuple(float(x) for x in sd), direction="forward",
                         geometry_file=str(hp), trajectory_file=str(fm_path), geometry_sha256=_sha(hp),
                         trajectory_sha256=_sha(fm_path))
    completion = {"stage": "handoff", "joint_unchanged": True, "train_mode": src.get("candidate_id"),
                  "joint_fingerprint": {"files": {"geometry_file": joint.geometry_sha256,
                                                  "trajectory_file": joint.trajectory_sha256},
                                        "transforms_sha256": src["joint_fingerprint"]},
                  "producer": h["producer"], "status": src["status"]}
    warn = []
    if src["status"] != "accepted":
        warn.append(f"handoff status {src['status']}: DIAGNOSTIC asset, not an established physical digital twin")
    return HandoffInputs(
        phase5_dir=base, scene=h["object_id"], direction="forward", completion=completion,
        completion_source="handoff", complete_sha256=_sha(hp), setup={"source": src["run_dir"], "joint_type": kind},
        joint=joint, ply_path=comb, ply_sha256=_sha(comb), part_id=part, xyz=xyz,
        lineage={"gaussian_uid": uid, "original_id": uid, "parent_uid": par,
                 "provenance": np.zeros(n0 + n1, np.uint8), "unresolved": unres},
        ply_joint=pj, trajectory={"frame": f, "q": q, "posterior_sd_q": sd}, appearance=None,
        unresolved_originals=None, not_for_results=src["status"] != "accepted", handoff=h, part_sources=srcs,
        T_Wc_P=T_Wc_P, warnings=warn)


def verify_split_matches_handoff(inp: HandoffInputs, asset_dir) -> dict:
    """The exported visual/{static,moving}.ply must be field-for-field identical to the producer's PLYs."""
    out = {}
    for name in ("static", "moving"):
        a = PlyData.read(inp.part_sources[name]["path"])["vertex"].data
        b = PlyData.read(str(Path(asset_dir) / "visual" / f"{name}.ply"))["vertex"].data
        same = a.dtype == b.dtype and len(a) == len(b) and all(
            np.array_equal(np.ascontiguousarray(a[k]).view(np.uint8), np.ascontiguousarray(b[k]).view(np.uint8))
            for k in a.dtype.names)
        if not same:
            raise HandoffError(f"visual/{name}.ply is not bit-identical (per field) to the producer PLY")
        out[name] = dict(rows=len(a), fields=list(a.dtype.names), bitwise_equal=True)
    return out
