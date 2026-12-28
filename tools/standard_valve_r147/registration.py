"""Match a centered Standard gripper task to the registered unladen hull."""

from types import SimpleNamespace

import numpy as np
import warp as wp

from uuv_mujoco.assembly_runtime import open_assembly
from uuv_mujoco.physics import r147
from uuv_mujoco.station_setup import Setup
from uuv_mujoco.subsea.standard_valve import VALVE

from .surface import ValveHull


def _match(actual, expected, label):
    if np.shape(actual) != np.shape(expected) or not np.allclose(actual, expected, atol=1e-10, rtol=0):
        raise ValueError(f"Unregistered valve assembly ({label})")


def check_model(model, bare):
    """Check the common dry bodies and site actuators before binding GPU buffers."""
    if (bare.nbody != 8 or bare.nu != 6 or bare.opt.timestep != .0005
            or model.nbody != 14 or model.nu != 8 or model.opt.timestep != .002
            or model.opt.density or model.opt.viscosity):
        raise ValueError("Expected a bare 2 kHz reference and a 500 Hz Standard valve task")
    _match(model.opt.gravity, (0., 0., -9.81), "gravity")
    expected = [bare.body(i).name for i in range(1, 8)] + [
        "arm_mount", "arm_tool", "arm_piston", "jaw_left", "jaw_right", "valve_rotor"]
    if [model.body(i).name for i in range(1, 14)] != expected:
        raise ValueError("Unexpected Standard body order or payload")
    for field in ("body_ipos", "body_mass", "body_inertia", "body_iquat", "body_parentid"):
        _match(getattr(model, field)[1:8], getattr(bare, field)[1:8], field)
    for field in ("body_pos", "body_quat"):
        _match(getattr(model, field)[2:8], getattr(bare, field)[2:8], field)
    _match(model.body_mass[1:8].sum(), r147.MASS, "dry mass")
    for field in ("actuator_gear", "actuator_trntype", "actuator_gaintype", "actuator_dyntype",
                  "actuator_biastype", "actuator_gainprm", "actuator_forcelimited"):
        _match(getattr(model, field)[:6], getattr(bare, field), field)
    for i, name in enumerate(r147.BLUEROV2_SERVO_MAP):
        site = model.site("thr_" + name)
        lo, hi = model.actuator_ctrlrange[i]
        if (model.actuator(i).name != name or tuple(model.actuator_trnid[i]) != (site.id, -1)
                or model.site_bodyid[site.id] != 1
                or (model.actuator_ctrllimited[i] and not (lo <= -35 and hi >= 35))):
            raise ValueError(f"Unexpected valve transmission {name}")
        _match(site.pos, r147.SITES[i], name)
        _match(site.quat, (1., 0., 0., 0.), name)


def bind(plant, errors, precision):
    """Use the normal Live registration only for its supported unladen assembly."""
    n = plant.worlds
    ctrl = plant.control.mujoco.ctrl
    if (plant.dt != .002 or plant.solver.use_mujoco_cpu or plant.hull.surface != -VALVE[2]
            or plant.hull.currents.numpy().any() or ctrl.shape != (8*n,) or not ctrl.is_contiguous
            or not np.array_equal(plant.ids, 13 * np.arange(n))):
        raise ValueError("Expected centered still-water CUDA worlds with eight controls")
    # This view includes the two jaw channels. WarpR147 reads columns 0..5 only.
    motors = SimpleNamespace(force=ctrl.reshape((n, 8)))
    with open_assembly(Setup().scene_config(), device="cpu", profile=r147.LIVE_PROFILE) as env:
        runtime = env["physics_setup"].physics.underwater_wrench_runtime
        check_model(plant.model, runtime.model)
        p = runtime.cpu_fluid.params
        if (p.name != r147.LIVE_PROFILE or p.facets.shape != (59004, 7)
                or p.added.shape != (6, 6) or len(r147.TERMS) != 7 or r147.TERMS[-1] != "world"):
            raise ValueError("Expected the full R147 Live law")
        hull = ValveHull(runtime, plant.ids, plant.device, motors, errors, precision)
        extra = plant.constants.lift - p.lift
        moment = plant.constants.lift * plant.constants.offset - p.lift * p.arm
        if (hull.added_mass_active or not np.isfinite(extra) or extra <= 0.
                or not np.isfinite(moment).all() or abs(moment[2]) >= 1e-10):
            raise ValueError("Unexpected hull history or gripper trim")
    # Share the arm's persistent current buffer. Full immersion is checked on
    # every tick in the translated frame, never inferred from a reset pose.
    hull.currents = plant.hull.currents
    hull.fractions.fill_(1.)
    hull.centroids.zero_()
    return hull, wp.float64(extra), wp.vec3d(*moment)
