"""Custom diagonal hydrodynamic damping and added-mass application."""

from __future__ import annotations

from typing import Any

import numpy as np

from physics.hull import damping_coefficients, diagonal_wrench


def _planar_correction(runtime, memory, dt, axes, velocity, damping, submerged):
    """Replace linear XY drag only, once per advancing, released sample."""
    hyd = runtime.hydrodynamics
    if np.any(hyd.added_mass_diag[:2]):
        raise ValueError("Planar fluid memory requires zero diagonal XY added mass")
    matrix = getattr(hyd, "full_matrix_hydrodynamics", None)
    if matrix is not None and matrix.active and np.any(matrix.config.added_mass_6x6[:2]):
        raise ValueError("Planar fluid memory conflicts with full-matrix XY added mass")
    if runtime.initial_depth_hold.get("active", False):
        memory.reset()
        return np.zeros(2)
    return damping * velocity + memory.force(
        runtime.data.time, dt, axes, velocity, damping, submerged,
    )


def _resident_planar_force(runtime, memory, hull, dt):
    """Sample the optional parcel at the same pre-solve pose as the resident hull."""
    from sim.runtime.underwater_hydrostatic_runtime import apply_hydrostatic_wrench

    if hull.dynamics.coupled is not None:
        raise ValueError("Planar fluid memory requires diagonal hull damping")
    data = runtime.data
    rotation = data.xmat[runtime.base_id].reshape(3, 3)
    wet = apply_hydrostatic_wrench(
        runtime, base_rot=rotation, base_origin=runtime.base_origin_world(),
        com=data.xipos[runtime.base_id],
    ).submerged
    # The resident hull supports uniform currents and unscaled coefficients.
    velocity, angular = runtime.body_velocity_local()
    relative = velocity - rotation.T @ hull.currents.numpy()[0]
    nu_rel_body = np.concatenate((relative, angular))
    scale = np.ones(6)
    linear, _ = damping_coefficients(hull.dynamics, nu_rel_body, scale, scale, wet)
    axes = rotation[:, :2]
    return axes @ _planar_correction(runtime, memory, dt, axes, relative[:2], linear[:2], wet)


def apply_custom_hydrodynamics(
    runtime: Any,
    *,
    base_rot: np.ndarray,
    lin_vel_body: np.ndarray,
    rel_lin_vel_world: np.ndarray,
    nu_rel_body: np.ndarray,
    rel_acc_body: np.ndarray,
    coefficient_scales,
    submerged: float,
    dt: float | None = None,
) -> None:
    hyd = runtime.hydrodynamics
    data = runtime.data
    base_id = int(runtime.base_id)
    surface_weight = max(0.0, 4.0 * submerged * (1.0 - submerged))
    if hyd.surface_heave_damping > 1e-9 and surface_weight > 1e-9:
        surface_force_world = np.array(
            [0.0, 0.0, -hyd.surface_heave_damping * surface_weight * float(rel_lin_vel_world[2])],
            dtype=np.float64,
        )
        data.xfrc_applied[base_id, 0:3] += surface_force_world

    rel_flow_world = hyd.water_current_world - (base_rot @ lin_vel_body)
    immersed_added_mass = hyd.added_mass_diag * coefficient_scales.added_mass_diag * submerged
    immersed_linear_damping, immersed_quadratic_damping = damping_coefficients(
        hyd, nu_rel_body, coefficient_scales.linear_damping_diag,
        coefficient_scales.quadratic_damping_diag, submerged,
    )

    hydro_wrench_body = diagonal_wrench(
        nu_rel_body, rel_acc_body, immersed_linear_damping,
        immersed_quadratic_damping, immersed_added_mass,
    )

    memory = getattr(runtime, "planar_fluid_memory", None)
    # A paused frame evaluates loads at the next step's timestamp. It must
    # leave both the parcel velocity and its integration clock untouched.
    if memory is not None and dt != 0.:
        hydro_wrench_body[:2] += _planar_correction(
            runtime, memory, runtime.model.opt.timestep if dt is None else dt,
            base_rot[:, :2], nu_rel_body[:2], immersed_linear_damping[:2], submerged,
        )

    disk = getattr(runtime, "transverse_disk", None)
    if disk is not None and submerged > 0.:
        # Standard site motors hold signed newtons between command updates.
        hydro_wrench_body += submerged * disk.wrench(nu_rel_body, data.ctrl)

    data.xfrc_applied[base_id, 0:3] += base_rot @ hydro_wrench_body[:3]
    data.xfrc_applied[base_id, 3:6] += base_rot @ hydro_wrench_body[3:]
    runtime.last_flow_world = rel_flow_world


__all__ = ["apply_custom_hydrodynamics"]
