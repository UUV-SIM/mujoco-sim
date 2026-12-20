"""ArduSub motor layouts and uncalibrated hull priors for the station."""
from dataclasses import dataclass
from math import isfinite

from .physics.thruster_mapping import (
    BLUEROV2_HORIZONTAL_THRUSTERS, BLUEROV2_SERVO_MAP, BLUEROV2_PROP_SPIN_SIGNS,
    BLUEROV2_VERTICAL_THRUSTERS,
)


@dataclass(frozen=True)
class EllipsoidPrior:
    """Estimated trim only. Drag comes from the assembled Hull."""

    half_height: float
    cob_z: float


@dataclass(frozen=True)
class Frame:
    number: int
    name: str
    horizontal: tuple[str, ...]
    vertical: tuple[str, ...]
    channels: tuple[str, ...]
    signs: tuple[int, ...]
    spin: tuple[int, ...]
    prior: EllipsoidPrior | None = None


# AP_Motors6DOF::sub_frame_t and setup_motors. Added counter-rotating pairs
# are assumptions. Scout implements the three SimpleROV-3 axes in FLU.
_HEAVY_VERTICAL = ("ver_rf", "ver_lf", "ver_rr", "ver_lr")
_LAYOUTS = {
    "standard": Frame(1, "VECTORED", BLUEROV2_HORIZONTAL_THRUSTERS, BLUEROV2_VERTICAL_THRUSTERS,
                      BLUEROV2_SERVO_MAP, (1,) * 6, BLUEROV2_PROP_SPIN_SIGNS),
    "heavy": Frame(2, "VECTORED_6DOF", BLUEROV2_HORIZONTAL_THRUSTERS, _HEAVY_VERTICAL,
                   BLUEROV2_HORIZONTAL_THRUSTERS + _HEAVY_VERTICAL, (1,) * 8,
                   BLUEROV2_PROP_SPIN_SIGNS + (-1, 1), EllipsoidPrior(.127, .020)),
    "scout": Frame(4, "SIMPLEROV_3", ("port", "starboard"), ("dive",),
                   ("starboard", "port", "dive"), (1, 1, -1), (1, -1, 1), EllipsoidPrior(.115, .012)),
}
FRAMES = {key: (frame.number, frame.name) for key, frame in _LAYOUTS.items()}


def _frame(setup):
    try:
        return _LAYOUTS[setup.vehicle]
    except KeyError as exc:
        raise ValueError("Unknown ArduSub frame") from exc


def mapping(setup):
    """Body axes are FLU. The Scout dive site points up, motor 3 drives down."""
    frame = _frame(setup)
    return frame.horizontal, frame.vertical, frame.channels, frame.signs


def curve_signs(setup):
    return (1,) * len(_frame(setup).channels)


def spin_signs(setup):
    return _frame(setup).spin


# The supported base profiles supply motor, environment and neutral settings.
# Hull-specific fields below are replaced or removed by profile(). Reject
# additional fitted terms even if a custom file reuses a stock profile name.
_REPLACED = {
    "profile_note", "half_height", "buoyancy_model", "buoyancy_scale", "cob_x_offset", "cob_z_offset",
    "displacement_source", "cad_refined", "linear_damping_linear", "linear_damping_angular",
    "quadratic_damping_linear", "quadratic_damping_angular",
}
_SHARED = {"thruster_voltage", "thruster_response_model", "thruster_force_max", "current_world",
           "water_current_world", "current_field", "free_surface"}
_INACTIVE = {"hydrostatic_restoring", "distributed_hydrodynamics", "hydrodynamic_matrices", "fossen_residual"}
_NEUTRAL = {
    "buoyancy_slope_scale": 1., "cob_torque_scale": 1., "buoyancy_point_blend": 1.,
    "linear_drag": 1., "angular_drag": 1., "air_linear_drag": 0., "air_angular_drag": 0.,
    "surface_heave_damping": 0., "heave_damping_scale": 1., "spin_gain": 0., "yaw_torque_scale": 1.,
}


def _validate_estimated_base(base):
    for key, value in base.items():
        if key in _SHARED or key in _REPLACED:
            continue
        if key in _NEUTRAL and value == _NEUTRAL[key]:
            continue
        if key in _INACTIVE and isinstance(value, dict) and not value.get("active"):
            continue
        if key in ("added_mass_linear", "added_mass_angular") and not any(value):
            continue
        raise ValueError(f"Standard-only or unsupported hull field cannot be transferred: {key}")


def profile(setup, base, hull):
    """Retain motor and water settings while isolating each hull's load model."""
    frame = _frame(setup)
    if tuple(hull.motors) != frame.horizontal + frame.vertical:
        raise ValueError("Assembled hull does not match the selected motor layout")
    result = dict(base)
    prior = frame.prior
    if prior is None:
        return result
    _validate_estimated_base(result)
    result.pop("displacement_source", None)
    result.pop("cad_refined", None)
    for key, vector in (("linear", hull.linear), ("quadratic", hull.quadratic)):
        if len(vector) != 6 or not all(isfinite(x) and x >= 0. for x in vector):
            raise ValueError("Expected six finite nonnegative hull damping coefficients")
        result[key + "_damping_linear"] = list(vector[:3])
        result[key + "_damping_angular"] = list(vector[3:])
    result.update(profile_note=f"{setup.vehicle} estimated hull, uncalibrated",
                  buoyancy_model="ellipsoid", buoyancy_scale=1., cob_x_offset=0.,
                  half_height=prior.half_height, cob_z_offset=prior.cob_z)
    return result
