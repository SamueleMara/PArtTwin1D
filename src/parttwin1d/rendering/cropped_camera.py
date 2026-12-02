"""Fixed ROI of a calibrated camera rendered directly at the policy resolution.

Continuous pixel convention (the one of the calibrated K: pixel centres at integer + 0.5 is NOT
assumed; a point projects to u = fx x/z + cx in the same coordinates the ROI is given in). For a
ROI with origin (u0, v0) and extent (w, h) in the source image, rendered at (W, H):

    K_crop = A @ K,   A = [[W/w, 0, -W u0 / w], [0, H/h, -H v0 / h], [0, 0, 1]]

so u_crop = (u - u0) W / w exactly. Extrinsics are unchanged. The same K_crop, resolution and pose are
used for the SAPIEN robot sensor and for gsplat; the real-image adapter (``crop_resize_real``) maps a
calibrated 640x480 image to the same ROI with an area-averaging resize whose sample grid matches this
convention (the source pixel block [u0 + i w/W, u0 + (i+1) w/W) -> output pixel i).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CropSpec:
    camera: str
    u0: float
    v0: float
    w: float
    h: float
    W: int
    H: int

    @classmethod
    def from_task(cls, task: dict) -> "CropSpec":
        """The primary view (``observation.camera`` / ``roi_xywh``)."""
        return cls.views_from_task(task)[0]

    @classmethod
    def views_from_task(cls, task: dict) -> list["CropSpec"]:
        """All policy views in order: the primary one, then ``observation.extra_views`` (same output size)."""
        o = task["observation"]
        views = [{"camera": o["camera"], "roi_xywh": o["roi_xywh"]}] + list(o.get("extra_views", []))
        out = []
        for v in views:
            u0, v0, w, h = (float(x) for x in v["roi_xywh"])
            out.append(cls(v["camera"], u0, v0, w, h, int(o["size"]), int(o["size"])))
        return out

    @property
    def A(self) -> np.ndarray:
        return np.array([[self.W / self.w, 0.0, -self.W * self.u0 / self.w],
                         [0.0, self.H / self.h, -self.H * self.v0 / self.h], [0.0, 0.0, 1.0]])

    def K_crop(self, K) -> np.ndarray:
        return self.A @ np.asarray(K, np.float64)

    def check_inside(self, width: int, height: int) -> None:
        if self.u0 < 0 or self.v0 < 0 or self.u0 + self.w > width or self.v0 + self.h > height:
            raise ValueError(f"ROI {self} outside the {width}x{height} calibrated image")

    def render_camera(self, spec):
        """RenderCamera of the ROI from a calibrated CameraSpec."""
        from .cameras import RenderCamera

        self.check_inside(spec.width, spec.height)
        if spec.name != self.camera:
            raise ValueError(f"crop of {self.camera} applied to camera {spec.name}")
        return RenderCamera(f"{spec.name}_roi", self.W, self.H, self.K_crop(spec.K), spec.T_world_camera, "calibrated")

    def to_json(self) -> dict:
        return {"camera": self.camera, "roi_xywh": [self.u0, self.v0, self.w, self.h], "size": [self.W, self.H],
                "A": self.A.tolist(), "convention": "continuous: u_crop = (u - u0) * W / w; no half-pixel offset"}


def project(K, T_world_camera, P_world) -> np.ndarray:
    """Pixel coordinates [N,2] of world points (OpenCV camera, c2w)."""
    V = np.linalg.inv(np.asarray(T_world_camera, np.float64))
    Pc = np.asarray(P_world, np.float64) @ V[:3, :3].T + V[:3, 3]
    uv = Pc @ np.asarray(K, np.float64).T
    return uv[:, :2] / uv[:, 2:3]


def crop_resize_real(image: np.ndarray, crop: CropSpec) -> np.ndarray:
    """Real calibrated image [480,640,3] uint8 -> the policy ROI [H,W,3] uint8 (area average).

    Integer ROI and integer scale factors use exact block means; otherwise a PIL BOX resize of the ROI.
    """
    from PIL import Image

    u0, v0, w, h = int(round(crop.u0)), int(round(crop.v0)), int(round(crop.w)), int(round(crop.h))
    if (u0, v0, w, h) != (crop.u0, crop.v0, crop.w, crop.h):
        raise ValueError("real-image adapter needs an integer ROI")
    roi = image[v0:v0 + h, u0:u0 + w]
    if w % crop.W == 0 and h % crop.H == 0:
        sy, sx = h // crop.H, w // crop.W
        out = roi.reshape(crop.H, sy, crop.W, sx, -1).astype(np.float64).mean((1, 3))
        return np.clip(np.round(out), 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(roi).resize((crop.W, crop.H), Image.BOX))
