"""R147 panel pressure and instantaneous added inertia for immersed Standard six.

All body wrenches are FLU at the dry COM. Newton/MuJoCo owns weight and the six
nominal site forces. The normal actuator step adds the shaft torque once. Both
are inputs to the momentum balance, never additional copies in the fluid output.
"""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import warnings
from xml.etree.ElementTree import Element

import numpy as np

from .hull import cross_momentum
from .rigid_math import _cross
from .thruster_mapping import BLUEROV2_SERVO_MAP

ARCHIVE_PROFILES = ("bluerov2_r147", "bluerov2_r147_moment", "bluerov2_r147_neutral")
LIVE_PROFILE = "bluerov2_r147_live"
REPLAY_PROFILES = ARCHIVE_PROFILES + ("bluerov2_r147_pool",)
PROFILES = REPLAY_PROFILES + (LIVE_PROFILE,)
TERMS = ("pressure", "circulation", "damping", "active", "wet", "inertia", "world")
ROOT = Path(__file__).resolve().parents[1] / "config" / "r147"
MANIFEST = "7b24c3ea1451b669a9ec7b7ad94459dad686442cb7ea7d8572066d3bf4bcdc9b"
RHO = 1007.3812179939846
MASS, GRAVITY = 10.012, 9.81
COM, INERTIA = (0., 0., .011), (.099, .178, .269)
_FACTORY_BAR30 = (-.15, .04, .0925)
DISK = 2. * RHO * np.pi * (.0381**2 - .020**2)
CD, CF = 1.0, 0.026957039455246874
# Reserve exponent headroom for the disk ratio and its squared Newton terms.
SQRT_MIN_NORMAL = float(np.sqrt(np.finfo(float).tiny))
# q - x = 1/q² is below half a binary64 ulp of x from 2**18 onward.
DISK_ASYMPTOTE = 2.**18


def _fixed(value):
    array = np.ascontiguousarray(value, dtype=np.float64)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class PressureTable:
    """Archived directional CFD data for offline comparisons only."""

    # Each row stores a cone's inverse and its three FLU wrenches per Pa.
    inverse: np.ndarray
    values: np.ndarray

    @classmethod
    def load(cls, path, digest, geometry_digest):
        document = path.read_bytes()
        if hashlib.sha256(document).hexdigest() != digest:
            raise ValueError("R147 pressure table hash mismatch")
        data = json.loads(document)
        if (data["solver"] != "Iteration-CFD" or data["geometry_sha256"] != geometry_digest
                or data["frame"] != "Body FLU about center of mass, vehicle relative to water"
                or data["units"] != "Pressure force / q (m^2), pressure moment / q (m^3). No skin friction."):
            raise ValueError("Unexpected R147 pressure source")
        directions = _fixed(data["directions"])
        triangles = np.asarray(data["triangles"])
        values = _fixed(data["pressure_over_q"])
        if (directions.shape != (26, 3) or values.shape != (26, 6)
                or triangles.shape != (48, 3) or triangles.dtype.kind not in "iu"
                or not np.array_equal(np.unique(triangles), np.arange(26))
                or not np.isfinite(values).all()
                or not np.allclose(np.linalg.norm(directions, axis=1), 1., rtol=0., atol=1.e-10)
                or np.any(np.sum(directions * values[:, :3], axis=1) >= 0.)):
            raise ValueError("Invalid R147 pressure nodes")
        # Require a closed hull around the origin, with every face supporting
        # all nodes on its inner side. This guarantees a cone for every ray.
        edges = np.stack((triangles, np.roll(triangles, 1, axis=1)), axis=-1).reshape(-1, 2)
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        columns = directions[triangles].transpose(0, 2, 1)
        if (np.any(counts != 2) or np.any(np.abs(np.linalg.det(columns)) < 1.e-10)
                or len(np.unique(np.sort(triangles, axis=1), axis=0)) != 48):
            raise ValueError("Invalid R147 pressure hull")
        inverse = _fixed(np.linalg.inv(columns))
        if np.any(inverse.sum(axis=1) @ directions.T > 1. + 1.e-10):
            raise ValueError("Invalid R147 pressure face")
        return cls(inverse, _fixed(values[triangles]))

    def wrench(self, u, rho):
        speed2 = u @ u
        if speed2 == 0.:
            return np.zeros(6)
        # Positive radial scaling cancels on normalization. Maximize the
        # smallest coordinate to tolerate roundoff on a shared edge.
        rays = self.inverse @ u
        face = rays.min(axis=1).argmax()
        weights = np.maximum(rays[face], 0.)
        return (.5 * rho * speed2) * ((weights / weights.sum()) @ self.values[face])


@lru_cache(maxsize=1)
def _tables():
    document = (ROOT / "model.json").read_bytes()
    if hashlib.sha256(document).hexdigest() != MANIFEST:
        raise ValueError("Unrecognized R147 manifest")
    model = json.loads(document)
    path = ROOT / "coefficients.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != model["coefficients_sha256"]:
        raise ValueError("R147 coefficient hash mismatch")
    with np.load(path, allow_pickle=False) as data:
        if sorted(data.files) != ["added", "facets"]:
            raise ValueError("Unexpected R147 coefficient tables")
        facets, added = _fixed(data["facets"]), _fixed(data["added"])
    if (facets.shape != (59004, 7) or added.shape != (6, 6)
            or not all(np.isfinite(a).all() for a in (facets, added))
            or np.any(facets[:, 6] <= 0.)
            or not np.allclose(added.T, added, rtol=0., atol=1.e-12)
            or np.linalg.eigvalsh(added).min() <= 0):
        raise ValueError("Invalid R147 coefficients")
    surface = model["surface"]
    if surface["Cf"] != CF or surface["Cd"] != CD or surface["multiplier"] != 1.:
        raise ValueError("R147 surface coefficients disagree with the manifest")
    return model, facets, added


SITES = _fixed([[.1355, -.1, 0.], [.1355, .1, 0.], [-.1475, -.1, 0.], [-.1475, .1, 0.],
                [.0025, -.1105, .0675], [.0025, .1105, .0675]])


def _basis():
    # The solver acts at the original XML sites. Preserve its rounded direction cosines.
    c = .707106781
    axes = np.array([[-c, -c, 0], [-c, c, 0], [c, -c, 0], [c, c, 0], [0, 0, -1], [0, 0, -1]])
    return _fixed(np.c_[axes, np.cross(SITES - COM, axes)])


@dataclass(frozen=True)
class Parameters:
    name: str
    facets: np.ndarray
    added: np.ndarray
    dry: np.ndarray
    basis: np.ndarray
    arm: np.ndarray
    lift: float
    damping: np.ndarray
    rho: float = RHO
    weight: float = MASS * GRAVITY

    scale = 1.  # Compatibility for callers of surface_integral.

    @property
    def disk(self):
        return DISK * (self.rho / RHO)

    @classmethod
    def for_profile(cls, name):
        if name not in PROFILES:
            raise ValueError("Select an explicit R147 profile")
        model, facets, added = _tables()
        lift = model["lift_N"]
        arm = np.array(model["sealed_arm_m"])
        rho = RHO
        damping = model["rotational_damping_Nms"]
        if name in ("bluerov2_r147_moment", "bluerov2_r147_neutral"):
            damping = model["trim_rotational_damping_Nms"]
        if name in ("bluerov2_r147_pool", LIVE_PROFILE):
            if name != LIVE_PROFILE:
                damping = np.zeros(3)
            rho = 1000.
            lift, arm = MASS * GRAVITY, [0., 0., .02]
            added = _fixed(added * (rho / RHO))
        elif name == "bluerov2_r147_moment":
            arm[1] += model["moment_offset_y_m"]
        elif name == "bluerov2_r147_neutral":
            # The neutral assumption changes total lift but preserves its first moment.
            arm *= lift / (MASS * GRAVITY)
            lift = MASS * GRAVITY
        return cls(name, facets, added, _fixed(np.diag([MASS]*3 + list(INERTIA))),
                   _basis(), _fixed(arm), lift, _fixed(damping), rho)


def disk_thrust(static, axial, disk=DISK):
    """Constant ideal power on the wet annulus for positive advance only."""
    static = np.asarray(static, dtype=np.float64)
    advance = np.maximum(0., np.sign(static) * axial)
    magnitude = np.where(static == 0., 1., np.abs(static))
    small = magnitude < SQRT_MIN_NORMAL
    if small.any():
        # Split the roots only on decaying channels. Squaring a large x can
        # overflow even when the final signed thrust rounds to zero.
        x = advance * np.sqrt(disk / np.where(small, 1., magnitude))
        x /= np.sqrt(np.where(small, magnitude, 1.))
        large = small & (x >= DISK_ASYMPTOTE) & np.isfinite(x)
        return static / np.where(large, x, _disk_ratio(np.where(large, 0., x)))
    return static / _disk_ratio(advance * np.sqrt(disk / magnitude))


def _disk_ratio(x):
    q = 1. + x
    for _ in range(7):
        q -= (q*q*(q-x) - 1.) / (q*(3.*q - 2.*x))
    return q


def surface_integral(facets, v, scale=1., rho=RHO):
    """Integrate pressure and shear from each facet's local velocity."""
    if scale != 1.:
        raise ValueError("R147 surface loads require unit scale")
    r, n = facets[:, :3], facets[:, 3:6]
    velocity = v[:3] + np.cross(v[3:], r)
    normal = np.sum(velocity * n, axis=1, keepdims=True)
    tangent = velocity - normal * n
    pressure = CD * np.maximum(normal, 0.)**2 * n
    shear = CF * np.linalg.norm(tangent, axis=1, keepdims=True) * tangent
    force = (-.5 * rho) * facets[:, 6:] * (pressure + shear)
    return np.concatenate((force.sum(0), np.cross(r, force).sum(0)))


class Loads:
    """A single immersed load owner, with diagnostic terms for CPU/device audits."""

    def __init__(self, params):
        self.params = p = params
        self.projection = p.added @ np.linalg.inv(p.dry + p.added)
        translation = p.added[:3, :3]
        self.deviator = translation - np.eye(3) * (np.trace(translation) / 3.)
        self.integral = _surface_solver(p)

    def evaluate(self, rot, v, static, shaft, *, fraction=1., arm=None):
        p = self.params
        if not 0. <= fraction <= 1.:
            raise ValueError("Invalid R147 submerged fraction")
        if p.name != LIVE_PROFILE and (fraction != 1. or arm is not None):
            raise ValueError("R147 replay requires full immersion")
        surface = self.integral(v)
        z = self.deviator @ v[:3]
        circulation = np.concatenate((_cross(v[3:], z), _cross(v[:3], z)))
        damping = np.zeros(6)
        damping[3:] = -p.damping * v[3:]
        active = disk_thrust(static, p.basis @ v, p.disk)
        added, projection = p.added, self.projection
        if fraction < 1.:
            # Uniform wet-volume approximation, including disk thrust.
            # Recompute the coupled solve with the instantaneous added mass.
            surface *= fraction
            circulation *= fraction
            damping *= fraction
            active *= fraction
            added = fraction * p.added
            projection = added @ np.linalg.inv(p.dry + added)
        wet = surface + circulation + damping + p.basis.T @ (active - static)
        if fraction < 1.:
            # The actuator step applies the entire shaft torque and site
            # forces once. Subtract their dry share without changing commands.
            wet[3:] -= (1. - fraction) * shaft
        lift = (p.lift * fraction) * rot[2]
        moment = _cross(p.arm if arm is None else arm, lift)
        rhs = wet + p.basis.T @ static
        rhs[:3] += lift - p.weight * rot[2]
        rhs[3:] += moment + shaft
        added_transport = cross_momentum(added, v)
        inertia = -projection @ (rhs - cross_momentum(p.dry, v) - added_transport) - added_transport
        reaction = wet + inertia
        world = np.concatenate((rot @ (reaction[:3] + lift), rot @ (reaction[3:] + moment)))
        return dict(pressure=surface, circulation=circulation, damping=damping, active=active,
                    wet=wet, inertia=inertia, world=world)

    def apply(self, runtime, origin, rot, com, surface, velocity, linear_velocity):
        hull = runtime.hydrodynamics.displacement_hull
        fraction, arm = 1., None
        if self.params.name == LIVE_PROFILE:
            if not np.isfinite(surface):
                raise ValueError("Invalid R147 waterline")
            if surface - origin[2] < hull.radius:
                fraction, center = hull.submerged(origin, rot, surface)
                if not -1.e-12 <= fraction <= 1. + 1.e-12 or not np.isfinite(center).all():
                    raise ValueError("Invalid R147 submerged geometry")
                fraction = min(1., max(0., fraction))
                # Apply only the centroid shift to the registered unladen trim.
                arm = self.params.arm + rot.T @ (center - origin) - hull.center
        elif surface - origin[2] < hull.radius and hull.submerged(origin, rot, surface)[0] < 1. - 1.e-7:
            raise ValueError("R147 replay requires full immersion")
        actuator = runtime.thruster_actuator_runtime
        terms = self.evaluate(rot, velocity, runtime.data.ctrl, actuator.last_reaction_torque_body,
                              fraction=fraction, arm=arm)
        self.last_terms = terms
        runtime.data.xfrc_applied[runtime.base_id] = terms["world"]
        runtime.last_buoy_force = np.array([0., 0., self.params.lift * fraction])
        runtime.last_buoy_point = com + rot @ (self.params.arm if arm is None else arm)
        runtime.last_distributed_hydrodynamics_result = None
        runtime.last_full_matrix_wrench_body.fill(0.)


def _surface_solver(p):
    library = Path(__file__).with_name("_r147.so")
    source = Path(__file__).with_suffix(".cpp")

    def reference(v):
        return surface_integral(p.facets, v, rho=p.rho)

    if not library.is_file():
        return reference
    try:
        if p.name == LIVE_PROFILE and library.stat().st_mtime_ns < source.stat().st_mtime_ns:
            raise OSError("older than r147.cpp")
        solve = ct.CDLL(str(library)).uuv_r147_facets_v3
    except (OSError, AttributeError) as exc:
        if p.name != LIVE_PROFILE:
            raise
        warnings.warn(f"R147 native solver unavailable ({exc}). Using slower NumPy loads.", RuntimeWarning)
        return reference
    vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, shape=(6,), flags="C_CONTIGUOUS")
    solve.argtypes = [ct.c_void_p, ct.c_size_t, vector, ct.c_double, ct.c_double, ct.c_double, vector]
    solve.restype = None
    rows = p.facets.T.copy()

    def integral(v):
        out = np.empty(6)
        solve(rows.ctypes.data, rows.shape[1], np.ascontiguousarray(v, dtype=np.float64),
              .5 * p.rho, CD, CF, out)
        return out

    return integral


def check_transmissions(m):
    """Require direct unit-gain site forces in the registered FLU axes."""
    import mujoco as mj

    sites = [m.site("thr_" + name).id for name in BLUEROV2_SERVO_MAP]
    if (m.nu != 6 or np.any(m.actuator_trntype != mj.mjtTrn.mjTRN_SITE)
            or not np.array_equal(m.actuator_trnid[:, 0], sites) or np.any(m.actuator_trnid[:, 1] != -1)
            or np.any(m.site_bodyid[sites] != 1) or np.any(m.actuator_gear[:, 3:])
            or np.any(m.actuator_gaintype) or np.any(m.actuator_biastype) or np.any(m.actuator_dyntype)
            or np.any(m.actuator_gainprm[:, 0] != 1.) or np.any(m.actuator_forcelimited)
            or np.any(m.actuator_ctrllimited & ((m.actuator_ctrlrange[:, 0] > -60.)
                                               | (m.actuator_ctrlrange[:, 1] < 60.)))
            or not np.allclose(m.site_quat[sites], [1., 0., 0., 0.], atol=1.e-10, rtol=0.)
            or not np.allclose(m.body_iquat[1], [1., 0., 0., 0.], atol=1.e-10, rtol=0.)):
        raise ValueError("R147 requires the registered Standard transmission and inertia axes")


def check_factory_bar30(base: Element) -> None:
    """Check the original Standard XML site before a layout can mask a source change."""
    sites = base.findall(".//site[@name='bar30_site']")
    if (base.tag != "body" or base.get("name") != "base_link" or len(sites) != 1
            or sites[0] not in base or "fromto" in sites[0].attrib):
        raise ValueError("R147 requires one factory bar30_site directly on base_link")
    position = tuple(map(float, sites[0].get("pos", "").split()))
    if position != _FACTORY_BAR30:
        raise ValueError("R147 factory bar30_site position changed")


def _check_bar30(model, name, setup):
    """Only a declared Live primary can move the observation point on the hull."""
    expected = _FACTORY_BAR30
    if name == LIVE_PROFILE:
        primary = [mount for mount in getattr(setup, "sensor_mounts", ())
                   if mount.kind == "bar30" and mount.role == "primary"]
        if len(primary) > 1:
            raise ValueError("R147 Live requires a unique primary Bar30")
        if primary:
            expected = primary[0].position_m
    try:
        site = model.site("bar30_site")
    except KeyError as exc:
        raise ValueError("R147 requires bar30_site") from exc
    if (model.site_bodyid[site.id] != 1 or model.body(1).name != "base_link"
            or not np.isfinite(site.pos).all() or not np.array_equal(site.pos, expected)):
        raise ValueError("R147 bar30_site must match the registered position on base_link")


def bind(name, runtime, *, setup=None):
    """Reject an unregistered scene or a second owner before either solver starts."""
    from sim.runtime.thruster_actuator_params import global_thruster_update_params
    from .cpu_fluid import _check_model

    _check_model(runtime)
    m, h = runtime.model, runtime.hydrodynamics
    hull = h.displacement_hull
    p = Parameters.for_profile(name)
    if (runtime.base_id != 1 or m.opt.timestep != .0005 or m.opt.density or m.opt.viscosity
            or h.thruster_loop_hz not in (80., 100.) or h.current_field_runtime.field.config.active
            or np.any(h.current_field_runtime.field.config.base_velocity_world_mps)
            or getattr(getattr(h, "free_surface", None), "active", False)
            or abs(runtime.rho - p.rho) > 1.e-9 or abs(runtime.gravity - GRAVITY) > 1.e-10
            or abs(m.body_subtreemass[1] - MASS) > 1.e-9 or len(hull.solids) != 62
            or tuple(m.actuator(i).name for i in range(m.nu)) != BLUEROV2_SERVO_MAP
            or runtime.cpu_fluid is not None or h.cob_torque_scale != 1. or h.buoyancy_scale != 1.
            or global_thruster_update_params(runtime.thruster_actuator_runtime).inflow.enabled
            or np.any(h.linear_damping_diag) or np.any(h.quadratic_damping_diag)):
        raise ValueError("R147 requires the registered Standard six in still water with a single fluid owner")
    check_transmissions(m)
    _check_bar30(m, name, setup)
    axes = m.actuator_gear[:, :3]
    locations = np.array([m.site("thr_" + n).pos for n in BLUEROV2_SERVO_MAP])
    basis = np.c_[axes, np.cross(locations - COM, axes)]
    sealed = RHO * GRAVITY * hull.volume * (hull.center - COM)
    reference = Parameters.for_profile("bluerov2_r147")
    for value, expected in ((m.body_ipos[1], COM), (m.body_inertia[1], INERTIA),
                            (basis, p.basis),
                            (locations, SITES),
                            (sealed, reference.arm * reference.lift)):
        if not np.allclose(value, expected, rtol=0., atol=1.e-10):
            raise ValueError("R147 mass, mount, input axes or sealed displacement changed")
    runtime.cpu_fluid = Loads(p)
