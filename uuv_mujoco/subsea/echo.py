"""CPU single-bounce forward-looking imaging sonar approximation.

Intensities are uncalibrated linear values; multipath and coherent phase are omitted.
"""
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache

import mujoco
import numpy as np


@dataclass(frozen=True)
class EchoConfig:
    range_m: float = 10.0
    bins: int = 512
    beams: int = 256
    hz: float = 10.0
    seed: int = 0
    noise: bool = True
    mode: str = "near"
    min_range_m: float = 0.2
    elevation_samples: int = 9
    vertical_fov_deg: float = 20.0
    sound_speed_m_s: float = 1500.0
    attenuation_db_m: float = 0.08
    water_surface_z: float = 0.0
    site: str = "echo_site"
    beamwidth_deg: float | None = None
    radial_spread_bins: float = 0.35

    @classmethod
    def live(cls, seed=0, **options):
        """Default transducer settings on the shared 2 kHz clock."""
        return cls(**dict(dict(bins=384, beams=192, elevation_samples=7, hz=5., seed=seed), **options))

    def __post_init__(self):
        dimensions = (self.bins, self.beams, self.elevation_samples)
        scalars = (self.range_m, self.min_range_m, self.hz, self.vertical_fov_deg,
                   self.sound_speed_m_s, self.attenuation_db_m, self.water_surface_z,
                   self.radial_spread_bins)
        if (any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v < 1 for v in dimensions)
                or self.bins * self.beams > 4_194_304 or self.beams * self.elevation_samples > 1_000_000
                or any(not np.isfinite(v) for v in scalars)
                or self.mode not in ("near", "far") or self.range_m <= self.min_range_m
                or self.min_range_m < 0 or self.hz <= 0 or self.sound_speed_m_s <= 0
                or not 0 < self.vertical_fov_deg < 180 or self.attenuation_db_m < 0
                or not 0 <= self.radial_spread_bins <= 2
                or (self.beamwidth_deg is not None and (not np.isfinite(self.beamwidth_deg) or not 0 <= self.beamwidth_deg <= 10))
                or not isinstance(self.seed, (int, np.integer)) or self.seed < 0
                or not isinstance(self.site, str) or not self.site):
            raise ValueError("Invalid imaging sonar configuration")
        if not np.isfinite(2 * (self.range_m / self.sound_speed_m_s)) or not np.isfinite(1 / self.hz):
            raise ValueError("Imaging sonar timing must be finite")

    @property
    def fov_deg(self):
        return 120.0 if self.mode == "near" else 90.0

    @property
    def azimuth_width_deg(self):
        if self.beamwidth_deg is not None:
            return self.beamwidth_deg
        return 1.5 if self.mode == "near" else 2.5

    @property
    def frequency_khz(self):
        return 700 if self.mode == "near" else 400


@dataclass(frozen=True)
class EchoFrame:
    intensity: np.ndarray
    capture_s: float
    arrival_s: float
    valid: bool
    config: EchoConfig
    ranges_m: np.ndarray
    bearings_rad: np.ndarray
    range_edges_m: np.ndarray
    sequence: int
    epoch: int
    config_hash: str
    sensor_frame: str = "echo_site"
    parent_frame: str = "base_link"


def _reflectivity(name):
    name = name.lower()
    for prefix, value in (("pipe_", .8), ("flange_", .9), ("valve_", .8),
                          ("defect_", .65), ("net_", .25), ("seabed", .35),
                          ("rock_", .55), ("piling_", .7), ("tool", .8),
                          ("arm", .8), ("jaw", .8)):
        if name.startswith(prefix):
            return value
    return .5


class Imager:
    def __init__(self, model, config=None):
        if config is None:
            config = EchoConfig()
        self.model, self.config = model, config
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, config.site)
        if self.site_id < 0:
            raise ValueError(f"Missing sonar site: {config.site}")
        self.edges = np.linspace(config.min_range_m, config.range_m, config.bins + 1)
        self.ranges = (self.edges[:-1] + self.edges[1:]) / 2
        self.bearings = (np.zeros(1) if config.beams == 1 else
                         np.deg2rad(np.linspace(-config.fov_deg / 2, config.fov_deg / 2, config.beams)))
        parent = int(model.site_bodyid[self.site_id])
        self.parent_frame = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent) or "world"
        elevation = (np.zeros(1) if config.elevation_samples == 1 else
                     np.deg2rad(np.linspace(-config.vertical_fov_deg / 2, config.vertical_fov_deg / 2, config.elevation_samples)))
        b, e = np.meshgrid(self.bearings, elevation, indexing="ij")
        self.local_rays = np.column_stack((np.cos(e).ravel() * np.cos(b).ravel(),
                                           -np.cos(e).ravel() * np.sin(b).ravel(), np.sin(e).ravel()))
        weights = np.exp(-.5 * (e / np.deg2rad(config.vertical_fov_deg / 4)) ** 2)
        self.weights = (weights / weights.sum(axis=1, keepdims=True)).ravel()
        self.material = np.array([_reflectivity(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "") for i in range(model.ngeom)])
        self.config_hash = hashlib.sha256(json.dumps(config.__dict__, sort_keys=True).encode()).hexdigest()

    def capture(self, data, sequence=0, epoch=0, *, surface_z=None):
        c = self.config
        if any(not isinstance(v, (int, np.integer)) or v < 0 for v in (sequence, epoch)):
            raise ValueError("sequence and epoch must be nonnegative integers")
        capture = float(data.time)
        if not np.isfinite(capture):
            raise ValueError("capture time must be finite")
        image = np.zeros((c.bins, c.beams), dtype=np.float32)
        origin = data.site_xpos[self.site_id].copy()
        surface = c.water_surface_z if surface_z is None else surface_z
        if not np.isfinite(surface):
            raise ValueError("ECHO surface must be finite")
        valid = bool(origin[2] < surface)
        if valid:
            rays = np.ascontiguousarray(self.local_rays @ data.site_xmat[self.site_id].reshape(3, 3).T)
            n = len(rays)
            ids = np.empty(n, dtype=np.int32)
            distance = np.empty(n)
            normals = np.empty((n, 3))
            mujoco.mj_multiRay(self.model, data, origin, rays.ravel(), np.array([1, 1, 1, 1, 0, 0], dtype=np.uint8), True, -1, ids, distance, normals.ravel(), n, c.range_m)
            good = (ids >= 0) & (distance >= c.min_range_m) & (distance <= c.range_m)
            idx = np.flatnonzero(good)
            if len(idx):
                d = distance[idx]
                bins = np.minimum(((d - c.min_range_m) / (c.range_m - c.min_range_m) * c.bins).astype(int), c.bins - 1)
                incidence = np.maximum(0, -np.einsum('ij,ij->i', rays[idx], normals[idx]))
                values = self.weights[idx] * self.material[ids[idx]] * incidence * 10 ** (-2 * c.attenuation_db_m * d / 10) / np.maximum(d, 1) ** 2
                np.add.at(image, (bins, idx // c.elevation_samples), values)
            beam_sigma = (c.azimuth_width_deg / 2.355 / (c.fov_deg / (c.beams - 1))) if c.beams > 1 else 0
            image = _spread(image, beam_sigma, axis=1)
            image = _spread(image, c.radial_spread_bins, axis=0)
            if c.noise:
                rng = np.random.default_rng(np.random.SeedSequence([c.seed, epoch, sequence]))
                image *= rng.rayleigh(np.sqrt(2 / np.pi), image.shape).astype(np.float32)
                image += rng.exponential(1e-5, image.shape).astype(np.float32)
        return EchoFrame(image, capture, capture + 2 * c.range_m / c.sound_speed_m_s, valid, c, self.ranges.copy(), self.bearings.copy(), self.edges.copy(), sequence, epoch, self.config_hash, c.site, self.parent_frame)


def _spread(image, sigma, axis):
    """Finite Gaussian point spread; normalize each source at clipped boundaries."""
    if sigma <= 0.01:
        return image
    radius = min(int(np.ceil(3 * sigma)), image.shape[axis] - 1)
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    size = image.shape[axis]
    norm = np.zeros(size)
    for offset, weight in zip(offsets, weights):
        lo, hi = max(0, -offset), min(size, size - offset)
        norm[lo:hi] += weight
    source = image / (norm[:, None] if axis == 0 else norm[None, :])
    out = np.zeros_like(image)
    for offset, weight in zip(offsets, weights):
        lo, hi = max(0, -offset), min(size, size - offset)
        if axis == 0:
            out[lo + offset:hi + offset] += weight * source[lo:hi]
        else:
            out[:, lo + offset:hi + offset] += weight * source[:, lo:hi]
    return out


@lru_cache(maxsize=4)
def _fan_map(width, range_m, min_range_m, fov_deg, bins, beams):
    height = width // 2 + 1
    x, y = np.meshgrid(np.linspace(-1, 1, width), np.linspace(1, 0, height))
    r = np.hypot(x, y) * range_m
    bearing = np.arctan2(x, y)
    mask = (r >= min_range_m) & (r <= range_m) & (np.abs(bearing) <= np.deg2rad(fov_deg / 2))
    ri = np.clip(((r - min_range_m) / (range_m - min_range_m) * bins).astype(np.int32), 0, bins - 1)
    bi = np.clip(np.rint((bearing / np.deg2rad(fov_deg) + .5) * (beams - 1)).astype(np.int32), 0, beams - 1)
    return mask, ri, bi


def fan_rgb(frame, width=720, gain_db=0.0, *, overlay=True, color=True, floor_db=None):
    """Render the fan. floor_db cuts linear intensity below 10**(floor_db/10), before gain.

    The optional floor is display-only and never modifies the frame intensity.
    """
    if (not isinstance(width, int) or not 64 <= width <= 2048 or not np.isfinite(gain_db)
            or abs(gain_db) > 120 or (floor_db is not None and
            (not np.isfinite(floor_db) or abs(floor_db) > 300))):
        raise ValueError("Invalid display width, gain or floor")
    height = width // 2 + 1
    c = frame.config
    mask, ri, bi = _fan_map(width, c.range_m, c.min_range_m, c.fov_deg, c.bins, c.beams)
    v = np.zeros(mask.shape)
    values = frame.intensity[ri[mask], bi[mask]]
    if floor_db is not None:
        values = np.where(values >= 10 ** (floor_db / 10), values, 0)
    v[mask] = values * 10 ** (gain_db / 10)
    v = np.clip(np.log1p(v * 1000) / np.log(1001), 0, 1)
    rgb = np.stack((v * 255, v * (190 if color else 255), v * (80 if color else 255)), axis=-1).astype(np.uint8)
    if overlay:
        try:
            import cv2
        except ImportError:
            return rgb
        center = (width // 2, height - 1)
        scale = (width - 1) / 2
        ink = (100, 125, 135)
        for fraction in (.25, .5, .75, 1.):
            rad = round(scale * fraction)
            cv2.ellipse(rgb, center, (rad, rad), 0, -90 - c.fov_deg / 2,
                        -90 + c.fov_deg / 2, ink, 1, cv2.LINE_AA)
            label = f"{c.range_m * fraction:g} m"
            cv2.putText(rgb, label, (center[0] + 4, max(12, center[1] - rad)),
                        cv2.FONT_HERSHEY_SIMPLEX, .35, ink, 1, cv2.LINE_AA)
        for angle in (-c.fov_deg / 2, 0, c.fov_deg / 2):
            a = np.deg2rad(angle)
            end = (int(center[0] + scale * np.sin(a)), int(center[1] - scale * np.cos(a)))
            cv2.line(rgb, center, end, ink, 1, cv2.LINE_AA)
            cv2.putText(rgb, f"{angle:+g} deg", (max(0, min(width - 65, end[0] - 20)), max(12, end[1] - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, .35, ink, 1, cv2.LINE_AA)
        if not frame.valid:
            cv2.putText(rgb, "NO WATER", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 90, 70), 1, cv2.LINE_AA)
    return rgb
