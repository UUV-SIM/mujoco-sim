"""Approximate homogeneous underwater optics for aligned RGB and axial depth.

The input is display-referred RGB, so reversing the sRGB transfer function is
only an approximation to scene radiance. The surface pass approximates refraction in screen space.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from uuv_mujoco.bridge.underwater_camera_render import CameraOpticalPathProjector

# Per-metre RGB attenuation, backscatter rate, and asymptotic veil in linear RGB.
_WATERS = {
    "clear": ((0.16, 0.065, 0.035), (0.035, 0.04, 0.05), (0.09, 0.20, 0.25)),
    "coastal": ((0.32, 0.16, 0.10), (0.10, 0.13, 0.16), (0.12, 0.25, 0.22)),
    "dark": ((0.38, 0.22, 0.15), (0.08, 0.11, 0.13), (0.012, 0.025, 0.028)),
}


def _focal(width: int, height: int, fovy_deg: float) -> float:
    if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int) or width < 1 or height < 1:
        raise ValueError("image dimensions must be positive integers")
    if not math.isfinite(fovy_deg) or not 0 < fovy_deg < 180:
        raise ValueError("vertical FOV must be finite and between 0 and 180 degrees")
    return 0.5 * height / math.tan(math.radians(fovy_deg) / 2)


def camera_intrinsics(model, camera, width: int, height: int) -> np.ndarray:
    """Return centered pinhole K using a named MuJoCo camera's vertical FOV."""
    import mujoco

    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if camera_id < 0:
        raise ValueError(f"camera {camera!r} not found")
    focal = _focal(width, height, float(model.cam_fovy[camera_id]))
    return np.array([[focal, 0., (width - 1) / 2],
                     [0., focal, (height - 1) / 2], [0., 0., 1.]])


@lru_cache(maxsize=3)
def _projection(w, h, fovy):
    return CameraOpticalPathProjector(width=w, height=h, fovy_degrees=fovy)


@lru_cache(maxsize=3)
def _suspension(seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1., 1., (1500, 3)), rng.uniform(.0005, .0025, 1500)


def _drift(image, depth, position, rotation, focal, t, seed, current, surface_z_m):
    """Advect a sparse periodic cloud in world coordinates and depth-test it."""
    h, w = depth.shape
    points, sizes = _suspension(seed)
    flow = np.asarray(current) + (.008, -.021, -.006)
    local = (points*5. + t*flow - position + 5.) % 10. - 5.
    xyz = local @ rotation
    z = -xyz[:, 2]
    valid = (z > .16) & (z < 4.6) & (local[:, 2] + position[2] < surface_z_m)
    u, v = (xyz[:, :2] * focal / np.maximum(z, .16)[:, None]).T
    x, y = u + (w-1)/2, (h-1)/2 - v
    valid &= (x > 0) & (x < w) & (y > 0) & (y < h)
    for i in np.flatnonzero(valid):
        sigma = min(3.6, .38 + focal * sizes[i] / z[i])
        radius = int(np.ceil(2.5*sigma))
        x0, y0 = max(0, int(x[i])-radius), max(0, int(y[i])-radius)
        x1, y1 = min(w, int(x[i])+radius+1), min(h, int(y[i])+radius+1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        blur = np.exp(-((xx-x[i])**2 + (yy-y[i])**2) / (2*sigma**2))
        weight = blur * (depth[y0:y1, x0:x1] > z[i]) * (.15/(1+z[i]**2))
        image[y0:y1, x0:x1] += weight[:, :, None] * (.84, .96, 1.)


def underwater(rgb: np.ndarray, axial_depth_m: np.ndarray, fovy_deg: float,
               water: str = "coastal", *, time_s: float = 0., lamps: bool = True,
               seed: int = 0, lit_input: bool = False,
               particles: bool = False, vignette: float = 0.,
               position=None, rotation=None, current=(0., 0., 0.), lamp_poses=None,
               far_m=None, pool=None, surface_z_m: float = 0.) -> np.ndarray:
    """Apply an approximate water path and optional unshadowed lamp illumination.

    Depth must be finite, non-negative axial metres, aligned with RGB. The
    supplied pose is the MuJoCo optical frame at capture. When available,
    it clips the path to the water and anchors particles in world coordinates.
    A pose-free fixture uses the fully submerged, camera-fixed approximation.
    """
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise TypeError("rgb must be a uint8 numpy array")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape (height, width, 3)")
    h, w = rgb.shape[:2]
    focal = _focal(w, h, fovy_deg)
    depth = np.asarray(axial_depth_m, dtype=np.float32)
    if depth.shape != (h, w) or not np.all(np.isfinite(depth)) or np.any(depth < 0):
        raise ValueError("axial depth must match RGB and contain finite non-negative metres")
    if water not in _WATERS:
        raise ValueError(f"unknown water profile {water!r}; choose clear, coastal, or dark")
    if not math.isfinite(time_s):
        raise ValueError("time_s must be finite")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not math.isfinite(vignette) or not 0. <= vignette <= 1.:
        raise ValueError("vignette must be finite and in [0, 1]")
    posed = position is not None or rotation is not None
    if posed:
        if position is None or rotation is None:
            raise ValueError("Camera position and rotation must be supplied together")
        position = np.asarray(position, dtype=float)
        rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
        if (position.shape != (3,) or not np.isfinite(position).all()
                or np.shape(current) != (3,) or not np.isfinite(current).all()):
            raise ValueError("Invalid camera position or current")
    projector = _projection(w, h, fovy_deg)
    path = projector.project(depth, camera_position_z_m=position[2] if position is not None else -1.,
                             camera_rotation=rotation if rotation is not None else np.eye(3),
                             water_surface_z_m=surface_z_m, max_path_length_m=1e6)
    encoded = rgb.astype(np.float32) / 255.
    linear = np.where(encoded <= 0.04045, encoded / 12.92,
                      ((encoded + 0.055) / 1.055) ** 2.4)
    attenuation, scatter, veil = (np.asarray(v, dtype=np.float32) for v in _WATERS[water])
    if not lit_input:
        if water == "dark":
            linear[path > 0.] *= .25
        if lamps:
            x = (np.arange(w, dtype=np.float32)[None, :] - (w - 1) / 2) / focal
            y = (np.arange(h, dtype=np.float32)[:, None] - (h - 1) / 2) / focal
            # Camera coordinates here are right, down, forward. Use the
            # actual emitter position and boresight whenever a rig is supplied.
            if lamp_poses is None:
                lamp_poses = [((offset, 0., 0.), (0., 0., 1.)) for offset in (-.15, .15)]
            illumination = np.zeros((h, w), dtype=np.float32)
            edge = math.cos(math.radians(67.5))
            for (px, py, pz), (ax, ay, az) in lamp_poses:
                dx, dy, dz = x * depth - px, y * depth - py, depth - pz
                distance = np.maximum(np.sqrt(dx*dx + dy*dy + dz*dz), 1e-5)
                cosine = (dx*ax + dy*ay + dz*az) / distance
                beam = np.clip((cosine - edge) / (1. - edge), 0., 1.)
                illumination += beam * np.exp(-.12*distance) / (1. + .30*distance**2)
            linear *= 1. + .55 * illumination[:, :, None]
    path = path[:, :, None]
    linear = linear * np.exp(-path * attenuation) + veil * (-np.expm1(-path * scatter))
    if posed and far_m is not None:
        from .water_interface import compose
        compose(linear, depth, position, rotation, focal, far_m, pool, time_s, surface_z_m)
    if particles and posed:
        _drift(linear, depth, position, rotation, focal, time_s, seed, current, surface_z_m)
    elif particles:
        # Sparse camera-relative near-field particles, occluded by closer surfaces.
        rng = np.random.default_rng(seed)
        for _ in range(min(100, max(1, h * w // 5000))):
            px, py = rng.uniform(0, w), rng.uniform(0, h)
            z = rng.uniform(0.35, 2.5)
            radius = rng.uniform(0.6, 1.8) * max(0.5, h / 720)
            x0, x1 = max(0, int(px - 3 * radius)), min(w, int(px + 3 * radius) + 1)
            y0, y1 = max(0, int(py - 3 * radius)), min(h, int(py + 3 * radius) + 1)
            yy, xx = np.ogrid[y0:y1, x0:x1]
            weight = np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * radius * radius))
            weight *= depth[y0:y1, x0:x1] > z
            linear[y0:y1, x0:x1] += weight[:, :, None] * np.array([0.12, 0.16, 0.15], dtype=np.float32)
    if vignette:
        x = (np.arange(w, dtype=np.float32)[None, :] - (w - 1) / 2) / max(w / 2, 1)
        y = (np.arange(h, dtype=np.float32)[:, None] - (h - 1) / 2) / max(h / 2, 1)
        linear *= (1. - vignette * np.minimum((x*x + y*y) / 2, 1.))[:, :, None]
    linear = np.clip(linear, 0., 1.)
    encoded = np.where(linear <= 0.0031308, linear * 12.92,
                       1.055 * linear ** (1. / 2.4) - 0.055)
    return np.rint(np.clip(encoded, 0., 1.) * 255.).astype(np.uint8)
