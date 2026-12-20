"""ArduSub motor layouts and uncalibrated hull priors for the station."""
from .physics.thruster_mapping import (
    BLUEROV2_HORIZONTAL_THRUSTERS, BLUEROV2_SERVO_MAP, BLUEROV2_PROP_SPIN_SIGNS,
    BLUEROV2_T200_FORWARD_SIGNS, BLUEROV2_VERTICAL_THRUSTERS,
)

# AP_Motors6DOF::sub_frame_t and setup_motors. Scout matches the three
# supported axes of SimpleROV-3, not the full commercial vehicle.
FRAMES = {"standard": (1, "VECTORED"), "heavy": (2, "VECTORED_6DOF"), "scout": (4, "SIMPLEROV_3")}


def mapping(setup):
    """Body axes are FLU. The Scout dive site points up, motor 3 drives down."""
    if setup.vehicle == "standard":
        return (BLUEROV2_HORIZONTAL_THRUSTERS, BLUEROV2_VERTICAL_THRUSTERS,
                BLUEROV2_SERVO_MAP, (1,) * 6)
    if setup.vehicle == "heavy":
        vertical = ("ver_rf", "ver_lf", "ver_rr", "ver_lr")
        return BLUEROV2_HORIZONTAL_THRUSTERS, vertical, BLUEROV2_HORIZONTAL_THRUSTERS + vertical, (1,) * 8
    if setup.vehicle == "scout":
        return ("port", "starboard"), ("dive",), ("starboard", "port", "dive"), (1, 1, -1)
    raise ValueError("Unknown ArduSub frame")


def curve_signs(setup):
    return (1,) * len(mapping(setup)[2])


def spin_signs(setup):
    # Assumed counter-rotating pairs on added motors, not a measured wiring diagram.
    return {"standard": BLUEROV2_PROP_SPIN_SIGNS, "heavy": BLUEROV2_PROP_SPIN_SIGNS + (-1, 1),
            "scout": (1, -1, 1)}[setup.vehicle]


def profile(setup, base, hull):
    """Retain the selected motor and fluid model. Replace only hull-specific priors."""
    result = dict(base)
    if setup.vehicle == "standard":
        return result
    if ("cad_body" in result or result.get("body_components")
            or result.get("hydrodynamic_matrices", {}).get("active")
            or result.get("fossen_residual", {}).get("active")):
        raise ValueError("Standard-only body or calibrated matrices cannot be transferred")
    # A pressure tube fitted to Standard cannot stand in for another hull.
    result.pop("displacement_source", None)
    result.pop("cad_refined", None)
    for key, vector in (("linear", hull.linear), ("quadratic", hull.quadratic)):
        result[key + "_damping_linear"] = list(vector[:3])
        result[key + "_damping_angular"] = list(vector[3:])
    result.update(profile_note=f"{setup.vehicle} estimated hull, uncalibrated",
                  buoyancy_model="ellipsoid", buoyancy_scale=1., cob_x_offset=0.,
                  half_height=.115 if setup.vehicle == "scout" else .127,
                  cob_z_offset=.012 if setup.vehicle == "scout" else .020)
    return result
