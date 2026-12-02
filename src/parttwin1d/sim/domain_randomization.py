"""Physical domain randomization of the passive revolute joint (the ONLY treatment variable).

Model (per environment, fixed between reconfigurations):

    J qdd + c qd + tau_f(qd) + tau_g(q) = tau_contact

* J (kg m^2) is realized through the door's inertial parameters, never as joint armature:
  ``k = J_sample / J_asset``, ``m = k m_asset``, ``I_C = k I_C_asset``, COM unchanged, so
  ``J(k) = h^T (R I_C R^T + m (r.r I - r r^T)) h`` scales exactly by k and the gravity torque
  ``m g x r`` scales by k too (zero for the red fridge asset: its COM is on the hinge axis).
* c (N m s/rad) is the joint drive damping with stiffness 0 and velocity target 0
  (``tau = -c qd``; PhysX integrates the drive implicitly).
* Coulomb friction is NOT part of the treatment: Td = 0 was identified for the fridge; it is held
  at the configured shared value (0) in every method.

Samples are drawn per environment from a ``DistributionSpec`` (uniform / log-uniform, multiplicative
around an identified value or absolute SI bounds) with their own numpy Generator (the physics RNG
stream, independent of the reset-state stream), logged with stable sample IDs, and applied to the
per-scene PhysX objects in ``_load_scene`` BEFORE GPU initialization (``apply_to_scene``), then
read back from the built objects (``readback``).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np

PARAMS = ("J", "c")
UNITS = {"J": "kg m^2", "c": "N m s/rad", "friction": "N m"}


@dataclass(frozen=True)
class ParamDist:
    family: str            # "uniform" | "loguniform" | "fixed"
    low: float = 0.0       # SI (after resolving a multiplicative spec)
    high: float = 0.0
    value: float = 0.0     # family == fixed

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if self.family == "fixed":
            return np.full(n, self.value, np.float64)
        if self.family == "uniform":
            return rng.uniform(self.low, self.high, n)
        if self.family == "loguniform":
            return np.exp(rng.uniform(math.log(self.low), math.log(self.high), n))
        raise ValueError(f"unknown distribution family {self.family!r}")

    def contains(self, x: float, rtol: float = 1e-9) -> bool:
        if self.family == "fixed":
            return abs(x - self.value) <= rtol * max(1.0, abs(self.value))
        return self.low * (1 - rtol) <= x <= self.high * (1 + rtol)


@dataclass(frozen=True)
class DistributionSpec:
    method: str                      # physics_informed | broad_dr | nominal
    physics_model: str               # "inertia_viscous" (J, c; friction fixed)
    J: ParamDist
    c: ParamDist
    friction: ParamDist
    provenance: dict = field(default_factory=dict)
    publication_ready: bool = False  # True only with identification uncertainty + independent broad prior

    def to_json(self) -> dict:
        return {"method": self.method, "physics_model": self.physics_model, "J": asdict(self.J),
                "c": asdict(self.c), "friction": asdict(self.friction), "units": UNITS,
                "provenance": self.provenance, "publication_ready": self.publication_ready}


def resolve_param(spec: dict, identified: float | None, name: str) -> ParamDist:
    """``{family, low, high}`` (SI) | ``{family, scale: [lo, hi]}`` (x identified) | ``{fixed: v}``."""
    if "fixed" in spec:
        return ParamDist("fixed", value=float(spec["fixed"]))
    fam = spec["family"]
    if "scale" in spec:
        if identified is None:
            raise ValueError(f"{name}: multiplicative spec needs an identified value")
        if identified <= 0:
            raise ValueError(f"{name}: identified value {identified} is not positive; a multiplicative range around "
                             "it is degenerate - use absolute bounds")
        lo, hi = (float(v) * identified for v in spec["scale"])
    else:
        lo, hi = float(spec["low"]), float(spec["high"])
    if not (0 < lo <= hi) and fam == "loguniform":
        raise ValueError(f"{name}: log-uniform needs 0 < low <= high, got [{lo}, {hi}]")
    if not lo <= hi:
        raise ValueError(f"{name}: low {lo} > high {hi}")
    return ParamDist(fam, lo, hi)


def build_spec(dr_cfg: dict, identified: dict) -> DistributionSpec:
    p = dr_cfg["parameters"]
    return DistributionSpec(
        method=dr_cfg["method"], physics_model=dr_cfg.get("physics_model", "inertia_viscous"),
        J=resolve_param(p["J"], identified.get("J"), "J"), c=resolve_param(p["c"], identified.get("c"), "c"),
        friction=resolve_param(p.get("friction", {"fixed": identified.get("friction", 0.0)}),
                               identified.get("friction"), "friction"),
        provenance=dict(dr_cfg.get("provenance", {})), publication_ready=bool(dr_cfg.get("publication_ready", False)))


@dataclass
class PhysicsSample:
    sample_id: str
    J: float
    c: float
    friction: float
    k: float           # J / J_asset (mass-distribution scale)

    def to_json(self) -> dict:
        return asdict(self)


class PhysicsSampler:
    """Seeded per-method sampler (physics RNG stream). IDs: ``<method>-s<seed>-<counter>``."""

    def __init__(self, spec: DistributionSpec, J_asset: float, seed: int, stream: str = "physics"):
        self.spec, self.J_asset = spec, float(J_asset)
        h = int(hashlib.sha256(f"{stream}:{seed}".encode()).hexdigest()[:15], 16)
        self.rng = np.random.default_rng(h)
        self.seed, self.counter = seed, 0

    def sample(self, n: int) -> list[PhysicsSample]:
        J = self.spec.J.sample(self.rng, n)
        c = self.spec.c.sample(self.rng, n)
        f = self.spec.friction.sample(self.rng, n)
        out = []
        for i in range(n):
            if not (np.isfinite(J[i]) and J[i] > 0 and np.isfinite(c[i]) and c[i] >= 0 and f[i] >= 0):
                raise ValueError(f"invalid physical sample J={J[i]} c={c[i]} friction={f[i]}")
            out.append(PhysicsSample(f"{self.spec.method}-s{self.seed}-{self.counter:07d}", float(J[i]), float(c[i]),
                                     float(f[i]), float(J[i] / self.J_asset)))
            self.counter += 1
        return out


# ----------------------------------------------------------------------------- physics


def _rot_wxyz(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def inertia_about_axis(mass: float, principal, cmass_pose, joint_pose_in_child) -> float:
    """J = h^T (R I_C R^T + m (r.r I - r r^T)) h  (SAPIEN joint axis = joint frame x)."""
    R_c = _rot_wxyz(cmass_pose.q)
    I_C = R_c @ np.diag(np.asarray(principal, np.float64)) @ R_c.T
    h = _rot_wxyz(joint_pose_in_child.q)[:, 0]
    r = np.asarray(cmass_pose.p, np.float64) - np.asarray(joint_pose_in_child.p, np.float64)
    I = I_C + float(mass) * (r @ r * np.eye(3) - np.outer(r, r))
    return float(h @ I @ h)


def check_inertia(principal, name: str = "link") -> None:
    a = np.asarray(principal, np.float64)
    if not (np.isfinite(a).all() and (a > 0).all()):
        raise ValueError(f"{name}: principal inertia must be positive and finite, got {a}")
    s = a.sum()
    if not all(2 * a[i] <= s * (1 + 1e-9) for i in range(3)):
        raise ValueError(f"{name}: principal inertia {a} violates the triangle inequality (not realizable)")


def apply_to_scene(articulation, joint_name: str, child_link: str, samples: list[PhysicsSample],
                   asset_inertial: dict) -> list[dict]:
    """Per-scene inertial + damping of the moving link / joint, before GPU initialization.

    ``asset_inertial``: mass, principal (3), cmass_p, cmass_q of the asset's moving link (read once from
    the freshly built objects, i.e. the URDF values). Returns requested + effective values per env.
    """
    joint = articulation.joints_map[joint_name] if hasattr(articulation, "joints_map") else None
    if joint is None:
        joint = next(j for j in articulation.get_joints() if j.name == joint_name)
    link = articulation.links_map[child_link]
    if len(samples) != len(link._objs) or len(samples) != len(joint._objs):
        raise ValueError(f"{len(samples)} physics samples for {len(link._objs)} scenes")
    m0, I0 = asset_inertial["mass"], np.asarray(asset_inertial["principal"], np.float64)
    records = []
    for i, s in enumerate(samples):
        lk, jt = link._objs[i], joint._objs[i]
        principal = (s.k * I0).tolist()
        check_inertia(principal, child_link)
        lk.mass = float(s.k * m0)
        lk.inertia = principal
        # cmass pose unchanged (COM and principal axes of the asset)
        # stiffness 0, force mode; the velocity target is PhysX's default 0 (setting it before GPU
        # initialization fails, see sim.env) -> tau = -c qd, no position servo
        jt.set_drive_properties(0.0, float(s.c), 3.4e38, "force")
        if s.friction != 0.0:
            # PhysX joint "friction" is a dimensionless coefficient, not a Coulomb torque; the twin's
            # Coulomb model (force-limited velocity drive) cannot coexist with the viscous drive here
            raise NotImplementedError("Coulomb friction > 0 is not part of this physics model (identified Td = 0)")
        jt.set_friction(0.0)
        records.append({"env": i, "sample_id": s.sample_id, "requested": {"J": s.J, "c": s.c, "friction": s.friction,
                                                                        "k": s.k}})
    for rec, eff in zip(records, readback(articulation, joint_name, child_link)):
        rec["effective"] = eff
    return records


def readback(articulation, joint_name: str, child_link: str) -> list[dict]:
    """Effective per-scene values read from the built PhysX objects."""
    joint = next(j for j in articulation.get_joints() if j.name == joint_name)
    link = articulation.links_map[child_link]
    out = []
    for lk, jt in zip(link._objs, joint._objs):
        jp = jt.get_pose_in_child()
        out.append({"mass": float(lk.mass), "principal_inertia": [float(v) for v in lk.inertia],
                    "cmass_p": [float(v) for v in lk.cmass_local_pose.p],
                    "J_axis": inertia_about_axis(lk.mass, lk.inertia, lk.cmass_local_pose, jp),
                    "drive_stiffness": float(jt.stiffness), "drive_damping": float(jt.damping),
                    "drive_force_limit": float(jt.force_limit), "drive_mode": str(jt.drive_mode),
                    "friction": float(jt.friction), "armature": [float(v) for v in np.atleast_1d(jt.armature)],
                    "limits": [[float(v) for v in r] for r in jt.limit]})
    return out


def asset_inertial(articulation, child_link: str) -> dict:
    lk = articulation.links_map[child_link]._objs[0]
    return {"mass": float(lk.mass), "principal": [float(v) for v in lk.inertia],
            "cmass_p": [float(v) for v in lk.cmass_local_pose.p], "cmass_q": [float(v) for v in lk.cmass_local_pose.q]}


def write_jsonl(path, rows, mode: str = "a") -> None:
    with open(path, mode) as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
