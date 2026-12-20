"""Fluid contract, model IO, and physics setup for the runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from sim.runtime.model_io_setup import RuntimeModelIoSetup
from sim.runtime.runner_control_path_log import log_runtime_control_path
from sim.runtime.runner_fluid_contract_setup import create_runner_fluid_contract_setup
from sim.runtime.runner_model_io_contract import create_runner_model_io_setup
from sim.runtime.runner_runtime_physics_contract import create_runner_runtime_physics


@dataclass
class RunnerPhysicsSetup:
    model_io: RuntimeModelIoSetup
    physics: Any
    fluid_model: str
    use_custom_hydrodynamics: bool


def create_runner_physics_setup(
    *,
    args,
    mujoco_module,
    np_module,
    config_dir: Path,
    sim_profile: dict,
    perf_cfg: Any,
    initial_setup,
    control_setup,
    plant_replay_direct_rcout: bool,
    env_float,
    env_flag,
    to_float_array,
    log: Callable[[str], None],
) -> RunnerPhysicsSetup:
    fluid_setup = create_runner_fluid_contract_setup(args=args, initial_setup=initial_setup)
    log_runtime_control_path(args)
    model_io = create_runner_model_io_setup(
        args=args,
        model=initial_setup.model,
        data=initial_setup.data,
        mujoco_module=mujoco_module,
        config_dir=config_dir,
        ros_bridge=control_setup.ros_bridge_runtime.get(),
    )
    physics = create_runner_runtime_physics(
        args=args,
        mujoco_module=mujoco_module,
        np_module=np_module,
        sim_profile=sim_profile,
        perf_cfg=perf_cfg,
        initial_setup=initial_setup,
        control_setup=control_setup,
        model_io=model_io,
        use_custom_hydrodynamics=fluid_setup.use_custom_hydrodynamics,
        plant_replay_direct_rcout=plant_replay_direct_rcout,
        env_float=env_float,
        env_flag=env_flag,
        to_float_array=to_float_array,
        log=log,
    )
    coupled = "r147" in sim_profile or str(getattr(args, "profile", "")).startswith("bluerov2_r147")
    if coupled:
        from physics.r147 import LIVE_PROFILE, bind
        if sim_profile.get("r147") != args.profile:
            raise ValueError("R147 requires an explicit, unambiguous study profile")
        setup = None
        if args.profile == LIVE_PROFILE:
            setup = getattr(args, "setup", None)
            if setup is None:
                raise ValueError("Live R147 requires a validated station assembly")
            setup.resolve_profile(args.profile, args.engine, args.device)
        bind(args.profile, physics.underwater_wrench_runtime, setup=setup)
    wrench = physics.underwater_wrench_runtime
    site = wrench.hydrostatic.cob_site_id
    # Profiles can move a marker compiled at the body origin. Refresh the
    # first load's lever arm in every runner, including recorded-PWM replay.
    if site >= 0:
        frames = mujoco_module.mjtSameFrame
        if np_module.any(wrench.model.site_pos[site]) and wrench.model.site_sameframe[site] == frames.mjSAMEFRAME_BODY:
            wrench.model.site_sameframe[site] = frames.mjSAMEFRAME_NONE
        mujoco_module.mj_fwdPosition(initial_setup.model, initial_setup.data)
        mujoco_module.mj_fwdVelocity(initial_setup.model, initial_setup.data)
    if coupled or (getattr(args, "setup", None) is not None and args.setup.direct_force_dt is None):
        from physics.hull_dynamics import bind_hull

        bind_hull(wrench)
    elif fluid_setup.use_custom_hydrodynamics:
        # Standalone Newton profiles keep mutable coefficients and skip bind_hull.
        from physics.hull import check_added_mass_feedback

        added = wrench.hydrodynamics.added_mass_diag
        if np_module.any(added):
            check_added_mass_feedback(wrench.model, wrench.base_id, added)
    return RunnerPhysicsSetup(
        model_io=model_io,
        physics=physics,
        fluid_model=fluid_setup.fluid_model,
        use_custom_hydrodynamics=fluid_setup.use_custom_hydrodynamics,
    )


__all__ = ["RunnerPhysicsSetup", "create_runner_physics_setup", "log_runtime_control_path"]
