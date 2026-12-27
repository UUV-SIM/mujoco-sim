"""Resolved, per-assembly hull inputs. History, commands and water samples stay local."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .hull import check_added_mass_feedback, damping_coefficients

if TYPE_CHECKING:
    from .r147 import Parameters


def _fixed(values, shape, name):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} requires finite coefficients of shape {shape}")
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(shape)


@dataclass(frozen=True, eq=False)
class HullDynamics:
    """SI coefficients about the dry COM, shared by host and resident loads.

    A missing coupled model selects diagonal drag with optional delayed inertia.
    A zero inertia vector disables that term. It does not imply measured zero
    added mass. Tool displacement has already been deducted from root lift.
    """

    linear_damping_diag: np.ndarray
    quadratic_damping_diag: np.ndarray
    negative_velocity_damping: np.ndarray | None
    added_mass_diag: np.ndarray
    heave_damping_scale: float
    yaw_damping_asymmetry: float
    surface_heave_damping: float
    half_height: float
    buoyancy_model: str
    buoyancy_slope_scale: float
    buoyancy_point_blend: float
    cob_torque_scale: float
    lift: float
    reference: np.ndarray
    cob: np.ndarray
    coupled: Parameters | None

    @classmethod
    def resolve(cls, runtime, coupled: Parameters | None = None) -> HullDynamics:
        hyd = runtime.hydrodynamics
        reverse = hyd.negative_velocity_damping
        if reverse is not None:
            reverse = _fixed(reverse, (2, 3), "Directional damping")
        linear = _fixed(hyd.linear_damping_diag, (6,), "Linear damping")
        quadratic = _fixed(hyd.quadratic_damping_diag, (6,), "Quadratic damping")
        added = _fixed(hyd.added_mass_diag, (6,), "added_mass_diag")
        if np.any(added < 0.):
            raise ValueError("added_mass_diag must contain six finite nonnegative coefficients")
        if coupled is not None and (np.any(linear) or np.any(quadratic) or np.any(added)
                                    or reverse is not None or hyd.surface_heave_damping):
            raise ValueError("Coupled and diagonal hull loads cannot share a force owner")
        # Only diagonal inertia feeds the previous acceleration back into
        # the solver. Check the assembled root before either backend starts.
        if np.any(added):
            check_added_mass_feedback(runtime.model, int(runtime.base_id), added)
        lift = (runtime.rho * runtime.gravity * hyd.neutral_volume * hyd.buoyancy_scale
                if coupled is None else coupled.lift)
        if not np.isfinite((hyd.heave_damping_scale, hyd.yaw_damping_asymmetry, hyd.surface_heave_damping,
                            hyd.half_height, hyd.buoyancy_slope_scale, hyd.buoyancy_point_blend,
                            hyd.cob_torque_scale, lift)).all():
            raise ValueError("Hull parameters must be finite")
        reference = _fixed(runtime.model.body_ipos[runtime.base_id], (3,), "Hull COM")
        site = runtime.hydrostatic.cob_site_id
        cob = runtime.model.site_pos[site] if site >= 0 else reference
        if coupled is not None:
            cob = reference + coupled.arm
        return cls(
            linear_damping_diag=linear, quadratic_damping_diag=quadratic, negative_velocity_damping=reverse,
            added_mass_diag=added, heave_damping_scale=hyd.heave_damping_scale,
            yaw_damping_asymmetry=hyd.yaw_damping_asymmetry, surface_heave_damping=hyd.surface_heave_damping,
            half_height=hyd.half_height, buoyancy_model=hyd.buoyancy_model,
            buoyancy_slope_scale=hyd.buoyancy_slope_scale, buoyancy_point_blend=hyd.buoyancy_point_blend,
            cob_torque_scale=hyd.cob_torque_scale, lift=lift, reference=reference,
            cob=_fixed(cob, (3,), "Hull CoB"), coupled=coupled,
        )

    def packed_damping(self) -> np.ndarray:
        """Forward six-axis and reverse translational coefficients for Warp."""
        linear, quadratic = self.linear_damping_diag, self.quadratic_damping_diag
        negative = self.negative_velocity_damping
        if negative is None:
            negative = linear[:3], quadratic[:3]
        values = np.concatenate((linear, quadratic, *negative)).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Damping coefficients must be finite in float32")
        return values


def bind_hull(runtime) -> None:
    """Share the exact resolved arrays with the existing CPU water and history owner."""
    hyd = runtime.hydrodynamics
    if hasattr(hyd, "hull_dynamics"):
        raise ValueError("Hull loads already bound")
    # Only r147.bind may install coupled loads after its mass, geometry,
    # site, actuator, current and profile gates have passed.
    coupled = None
    if runtime.cpu_fluid is not None:
        from .r147 import Loads

        if not isinstance(runtime.cpu_fluid, Loads):
            raise ValueError("Unsupported second CPU fluid owner")
        coupled = runtime.cpu_fluid.params
    model = HullDynamics.resolve(runtime, coupled)
    hyd.linear_damping_diag = model.linear_damping_diag
    hyd.quadratic_damping_diag = model.quadratic_damping_diag
    hyd.negative_velocity_damping = model.negative_velocity_damping
    hyd.added_mass_diag = model.added_mass_diag
    hyd.hull_dynamics = model


def steady_drag(runtime, velocity):
    """Evaluate the active model without advancing the plant or its inertia history."""
    model = runtime.hydrodynamics.hull_dynamics
    if model.coupled is not None:
        return runtime.cpu_fluid.evaluate(np.eye(3), velocity, np.zeros(6), np.zeros(3))["wet"]
    scale = np.ones(6)
    linear, quadratic = damping_coefficients(model, velocity, scale, scale)
    return -(linear + quadratic * np.abs(velocity)) * velocity
