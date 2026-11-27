"""Shared exporter through the producer-neutral handoff (articulated3dgs.handoff/v1): exact PLY round trip, joint frame
change, full URDF / MJCF / USD build with a measured synthetic physics spec, and fail-closed cases."""
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from plyfile import PlyData, PlyElement

from parttwin1d.assets.sim_export import ExportError, export_sim_asset
from parttwin1d.assets.sim_export.handoff import HandoffError, load_handoff, verify_split_matches_handoff

STATIC_BOX = (np.array([-0.30, -0.20, 0.00]), np.array([0.30, 0.20, 0.50]))
MOVING_BOX = {"revolute": (np.array([-0.28, -0.24, 0.02]), np.array([0.28, -0.21, 0.48])),
              "prismatic": (np.array([-0.25, -0.18, 0.05]), np.array([0.25, 0.15, 0.20]))}


def _rot(u, a):
    u = np.asarray(u, float) / np.linalg.norm(u)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _ply(path, xyz, rng, sh_rest=3):
    n = len(xyz)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(3 * sh_rest)] \
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    v = np.empty(n, dtype=[(k, "<f4") for k in names])
    v["x"], v["y"], v["z"] = xyz.T
    for k in names[3:]:
        v[k] = rng.normal(size=n).astype(np.float32)
    PlyData([PlyElement.describe(v, "vertex")]).write(str(path))


def _box_obj(lo, hi, T=np.eye(4)):
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    c = c @ T[:3, :3].T + T[:3, 3]
    f = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
    tris = [t for a, b, cc, d in f for t in ((a, cc, b), (a, d, cc))]
    return "".join(f"v {float(x)!r} {float(y)!r} {float(z)!r}\n" for x, y, z in c) + "".join(f"f {a} {b} {cc}\n" for a, b, cc in tris)


def make_handoff(root: Path, kind="revolute", status="accepted", hard=True, T=12):
    """Synthetic producer output. Wc != PLY frame (T_Wc_P is a non-trivial rigid map), SH degree 1."""
    rng = np.random.default_rng(0)
    root.mkdir(parents=True, exist_ok=True)
    T_Wc_P = np.eye(4)
    T_Wc_P[:3, :3] = _rot([0.3, -0.5, 0.8], 0.7)
    T_Wc_P[:3, 3] = [0.4, -0.2, 0.9]
    lo, hi = STATIC_BOX
    _ply(root / "static.ply", rng.uniform(lo, hi, (300, 3)), rng)
    lo, hi = MOVING_BOX[kind]
    _ply(root / "moving.ply", rng.uniform(lo, hi, (200, 3)), rng)
    # joint given in Wc; in the PLY frame it is axis_P = (0.1, 0.95, 0.2) through (0, -0.22, 0.25)
    axis_P = np.array([1.0, 0.05, 0.02]) if kind == "revolute" else np.array([0.1, -0.95, 0.2])
    axis_P /= np.linalg.norm(axis_P)
    o_P = np.array([0.0, -0.225, 0.25])
    q = np.r_[0.0, np.linspace(0.02, 0.6 if kind == "revolute" else 0.18, T - 1)]
    rows = [dict(original_frame=100 + 2 * t, source_frame_index=500 + 4 * t, timestamp_s=1.0 + 0.1 * t, q=float(q[t]),
                 q_valid=True, q_uncertainty=0.01, processing_index=t, direction="forward") for t in range(T)]
    (root / "frame_map.json").write_text(json.dumps(dict(rows=rows)))
    np.savez(root / "lineage.npz", static_gaussian_uid=np.arange(300), moving_gaussian_uid=np.arange(300, 500),
             static_parent_uid=-np.ones(300, int), moving_parent_uid=-np.ones(200, int),
             static_unresolved=np.zeros(300, np.uint8), moving_unresolved=np.zeros(200, np.uint8))
    joint = dict(type=kind, axis_Wc=(T_Wc_P[:3, :3] @ axis_P).tolist(),
                 origin_Wc=(T_Wc_P @ np.r_[o_P, 1])[:3].tolist() if kind == "revolute" else None, q_anchor=0.0,
                 q_unit="rad" if kind == "revolute" else "m", q_observed_range=[float(q.min()), float(q.max())],
                 reference_frame="Wc", uncertainty=None, selection_status="accepted" if status == "accepted" else "diagnostic")
    fp = hashlib.sha256((root / "frame_map.json").read_bytes() + json.dumps(joint, sort_keys=True).encode()).hexdigest()
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    part = lambda nm, n: dict(ply=f"{nm}.ply", ply_sha256=sha(root / f"{nm}.ply"), T_Wc_P=T_Wc_P.tolist(),
                              immutable_gaussian_fields=[], membership="hard", lineage="lineage.npz", n_gaussians=n)
    h = dict(schema="articulated3dgs.handoff/v1", object_id=f"synthetic_{kind}", producer="SyntheticTest",
             source=dict(run_dir="/nonexistent/run", git_sha="test", config_sha256="0", joint_fingerprint=fp,
                         gaussian_fingerprint="0", acquisition_world="Wc", coordinate_units="m_rad_s",
                         gaussian_parameter_space="P", canonical_anchor_original_frame=100,
                         canonical_anchor_timestamp_s=1.0, candidate_id=kind, status=status),
             joint=joint, frames=dict(file="frame_map.json", one_shared_q_per_original_frame=True),
             parts=dict(static=part("static", 300), moving=part("moving", 200)),
             validation=dict(joint_frozen_during_final_gaussian_training=True, joint_unchanged_proof="test",
                             reliable_metric_scale=True, heldout_render_checked=True, frame_equivalence_checked=True,
                             hard_membership=hard))
    (root / "handoff.json").write_text(json.dumps(h))
    return root / "handoff.json", dict(axis_P=axis_P, o_P=o_P, q=q, T_Wc_P=T_Wc_P)


def make_physics(root: Path, kind, joint) -> Path:
    """Measured box physics in capture (= PLY) coordinates, moving box posed at the last frame."""
    root.mkdir(parents=True, exist_ok=True)
    f = joint.frames[-1]
    Q, p = joint.transform(f)
    Tf = np.eye(4)
    Tf[:3, :3], Tf[:3, 3] = Q, p
    (root / "static_mesh.obj").write_text(_box_obj(*STATIC_BOX))
    (root / "moving_mesh.obj").write_text(_box_obj(*MOVING_BOX[kind], Tf))
    box_I = lambda lo, hi, m: m / 12 * np.diag([(hi - lo)[1] ** 2 + (hi - lo)[2] ** 2, (hi - lo)[0] ** 2 + (hi - lo)[2] ** 2,
                                                (hi - lo)[0] ** 2 + (hi - lo)[1] ** 2])
    lo_m, hi_m = MOVING_BOX[kind]
    q = np.asarray(joint.q)
    d = {"schema_version": 1,
         "registration": {"T_world_capture": np.eye(4).tolist(), "gravity_alignment": "declared",
                          "provenance": "synthetic fixture: declared"},
         "collision": {"static": {"source": "static_mesh.obj", "units": "m", "T_capture_mesh": np.eye(4).tolist(),
                                  "provenance": "measured"},
                       "moving": {"source": "moving_mesh.obj", "units": "m", "T_capture_mesh": np.eye(4).tolist(),
                                  "at_original_frame": int(f), "provenance": "measured"}},
         "links": {"static_link": {"mass_kg": 12.0, "com_capture_m": (0.5 * sum(STATIC_BOX)).tolist(),
                                   "inertia_com_capture_kg_m2": box_I(*STATIC_BOX, 12.0).tolist(), "provenance": "measured"},
                   "moving_link": {"mass_kg": 1.5, "com_capture_m": (Q @ (0.5 * (lo_m + hi_m)) + p).tolist(),
                                   "inertia_com_capture_kg_m2": (Q @ box_I(lo_m, hi_m, 1.5) @ Q.T).tolist(),
                                   "at_original_frame": int(f), "provenance": "measured"}},
         "joint": {"lower": min(0.0, float(q.min())), "upper": float(q.max()) + 0.1, "velocity_limit": 2.0,
                   "effort_limit": 5.0, "damping": 0.3, "coulomb_friction": 0.05, "provenance": "measured"},
         "contact": {"static_friction": 0.8, "dynamic_friction": 0.6, "restitution": 0.0, "provenance": "measured"}}
    path = root / "physics_spec.yaml"
    path.write_text(yaml.safe_dump(d, sort_keys=False))
    return path


class HandoffBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="handoff-test-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_joint_is_expressed_exactly_in_the_ply_frame(self):
        for kind in ("revolute", "prismatic"):
            h, gt = make_handoff(self.tmp / kind, kind)
            inp = load_handoff(h, workdir=self.tmp / f"wd_{kind}")
            np.testing.assert_allclose(inp.joint.axis, gt["axis_P"], atol=1e-12)
            if kind == "revolute":
                np.testing.assert_allclose(inp.joint.point, gt["o_P"], atol=1e-12)
            # A_P(q) = T_P_Wc A_Wc(q) T_Wc_P for every frame
            T_Wc_P = gt["T_Wc_P"]
            for f in inp.joint.frames:
                Q, p = inp.joint.transform(f)
                A_P = np.eye(4)
                A_P[:3, :3], A_P[:3, 3] = Q, p
                h_ = json.loads(h.read_text())["joint"]
                qf = inp.joint.q_of(f)
                u = np.asarray(h_["axis_Wc"])
                A_W = np.eye(4)
                if kind == "revolute":
                    A_W[:3, :3] = _rot(u, qf)
                    A_W[:3, 3] = (np.eye(3) - A_W[:3, :3]) @ np.asarray(h_["origin_Wc"])
                else:
                    A_W[:3, 3] = qf * u
                np.testing.assert_allclose(T_Wc_P @ A_P @ np.linalg.inv(T_Wc_P), A_W, atol=1e-12)

    def test_full_export_with_measured_physics(self):
        for kind in ("revolute", "prismatic"):
            h, _ = make_handoff(self.tmp / kind, kind)
            inp = load_handoff(h, workdir=self.tmp / f"wd_{kind}")
            spec = make_physics(self.tmp / f"phys_{kind}", kind, inp.joint)
            r = export_sim_asset(inp, physics_spec=spec, out_root=self.tmp / f"out_{kind}", producer="SyntheticTest",
                                 log=lambda *_: None)
            v = r.validation_report
            self.assertEqual(v["ply_split"]["status"], "PASS")
            self.assertEqual(v["analytic_kinematics"]["status"], "PASS")
            self.assertLess(v["analytic_kinematics"]["max_error"]["pos_m"], 1e-9)
            for fmt in ("urdf", "mjcf", "usd"):
                self.assertIn(v[fmt]["status"], ("PASS", "NOT_RUN"), (fmt, v[fmt]))
            self.assertEqual(v["urdf"]["status"], "PASS")
            if os.environ.get("PARTTWIN_SIM_PYTHON") or os.environ.get("RIGEULER_SIM_PYTHON"):
                self.assertEqual(v["mjcf"]["status"], "PASS")
                self.assertEqual(v["usd"]["status"], "PASS")
            for f in ("maniskill/model.urdf", "mujoco/model.xml", "asset.yaml", "object.yaml"):
                self.assertTrue((r.asset_root / f).is_file(), f)
            self.assertTrue(all(x["bitwise_equal"] for x in verify_split_matches_handoff(inp, r.asset_root).values()))

    def test_fail_closed(self):
        h, _ = make_handoff(self.tmp / "soft", "revolute", hard=False)
        with self.assertRaises(HandoffError):
            load_handoff(h, workdir=self.tmp / "wd1")
        h, _ = make_handoff(self.tmp / "amb", "revolute", status="ambiguous")
        with self.assertRaises(HandoffError):
            load_handoff(h, workdir=self.tmp / "wd2")
        load_handoff(h, workdir=self.tmp / "wd3", allow_status=("ambiguous",))     # explicit diagnostic opt-in only
        h, _ = make_handoff(self.tmp / "tamper", "prismatic")
        with open(self.tmp / "tamper" / "moving.ply", "r+b") as fh:
            fh.seek(-4, 2)
            fh.write(b"\x00\x00\x80\x3f")
        with self.assertRaises(HandoffError):
            load_handoff(h, workdir=self.tmp / "wd4")
        h, _ = make_handoff(self.tmp / "pivot", "prismatic")
        d = json.loads(h.read_text())
        d["joint"]["origin_Wc"] = [0.0, 0.0, 0.0]
        h.write_text(json.dumps(d))
        with self.assertRaises(HandoffError):
            load_handoff(h, workdir=self.tmp / "wd5")
        h, _ = make_handoff(self.tmp / "fp", "revolute")
        fm = json.loads((self.tmp / "fp" / "frame_map.json").read_text())
        fm["rows"][3]["q"] += 0.01
        (self.tmp / "fp" / "frame_map.json").write_text(json.dumps(fm))
        with self.assertRaises(HandoffError):
            load_handoff(h, workdir=self.tmp / "wd6")


if __name__ == "__main__":
    unittest.main()
