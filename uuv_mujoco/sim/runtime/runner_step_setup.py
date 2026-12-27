"""SimulationStepRuntime wiring for the MuJoCo runner."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable

from physics.engines import _use_cuda_graph, select_engine
from sim.runtime.simulation_step_runtime import SimulationStepRuntime
from sim.runtime.thruster_release_seed import seed_thruster_state_from_current_targets


@dataclass
class RunnerStepSetup:
    step_runtime: SimulationStepRuntime
    run_step: Callable
    publish_ros_once: Callable[[], None]
    publish_qgc_video_once: Callable[[], None]
    viewer_key_callback: Callable


def create_runner_step_setup(
    *,
    args,
    mujoco_module,
    initial_setup,
    control_setup,
    physics_setup,
    plant_replay_direct_rcout: bool,
) -> RunnerStepSetup:
    physics = physics_setup.physics
    args.engine = select_engine(args, replay=plant_replay_direct_rcout)
    device = getattr(args, "device", "cpu")
    graph = _use_cuda_graph(args.engine, device, getattr(args, "cuda_graph", None))
    wrench = getattr(physics, "underwater_wrench_runtime", None)
    # This load calculation uses the host query model for its mobility matrix.
    if getattr(wrench, "coupled_inertia", None) is not None and device != "cpu":
        raise ValueError("Coupled added mass requires CPU newton-mujoco")
    model_io = physics_setup.model_io
    remote_view = None
    if os.environ.get('UUV_REMOTE_VIEW_DIR'):
        from sim.runtime.remote_view_state import RemoteViewState
        try:
            remote_view = RemoteViewState(mujoco_module, initial_setup.model,
                                          os.environ['UUV_REMOTE_VIEW_DIR'])
        except Exception as error:
            print(f'[remote-view] unavailable: {error}', flush=True)

    def viewer_key_callback(keycode):
        control_setup.viewer_controls.handle_key(keycode)

    def publish_ros_once() -> None:
        if remote_view is not None:
            remote_view.publish(initial_setup.data)
        control_setup.ros_bridge_runtime.publish_once(
            data=initial_setup.data,
            initial_depth_hold=initial_setup.initial_depth_hold,
            real_start_status=control_setup.real_start_status,
        )

    def publish_qgc_video_once() -> None:
        control_setup.ros_bridge_runtime.publish_qgc_video_once(
            qgc_video=model_io.qgc_video,
            data=initial_setup.data,
        )

    fluid_mode = os.environ.get("UUV_FLUID_MODE", "legacy")
    if fluid_mode != "legacy":
        from physics.cpu_fluid import configure_fluid
        configure_fluid(fluid_mode, args, physics.underwater_wrench_runtime)
    mode = os.environ.get("UUV_SCHEDULE", "legacy")
    if os.environ.get("UUV_CONTROLLER", "inline") != "inline":
        if (os.environ["UUV_CONTROLLER"] != "process" or mode not in ("phased", "balanced")
                or getattr(control_setup.ros_bridge_runtime.get(), "controller", None) is None):
            raise ValueError("Expected an active controller process with phased or balanced SITL")
    worker = os.environ.get("UUV_PING_WORKER", "0")
    if worker != "0":
        from bridge.ping360_worker import worker_requested
        worker_requested(worker, mode, device)
    dvl_worker = os.environ.get("UUV_DVL_WORKER", "0")
    if dvl_worker != "0":
        from bridge.dvl_worker import DvlWorker, validate_dvl_worker
        validate_dvl_worker(dvl_worker, mode, device)
    if _host_loads(args, physics):
        from physics.newton_mujoco_step import NewtonMuJoCoStep
        integrator = NewtonMuJoCoStep(mujoco_module, initial_setup.model, args.scene,
                                      device=device, graph=graph, composed=True)
    else:
        from physics.newton_cuda_step import NewtonCudaStep
        bridge = control_setup.ros_bridge_runtime.get()
        composed = getattr(args, "setup", None) is not None or getattr(args, "external_scene", False)
        integrator = NewtonCudaStep(mujoco_module, initial_setup.model, initial_setup.data,
                                    args.scene, physics, graph=graph, device=device,
                                    source=getattr(bridge, "sensor_input", None),
                                    mounts=getattr(args, "device_mounts", False),
                                    composed=composed)
        if args.sitl and device == "cuda":
            # Ping360 owns a frozen query scene. Its pending scan normally
            # runs on this same tick, just after the GPU returns.
            native = getattr(bridge, "native_sensors", None)
            integrator._during_integration = getattr(native, "_flush_ping", None)
            if integrator._during_integration is not None:
                native._overlap_ping = True
    if _seed_release_actuators_enabled(plant_replay_direct_rcout):
        def seed_release_actuators():
            seed_thruster_state_from_current_targets(
                thruster_actuator_runtime=physics.thruster_actuator_runtime,
                base_id=initial_setup.base_id,
                vertical_names=model_io.vertical_names,
                horizontal_names=model_io.yaw_names,
                horizontal_order=model_io.horizontal_order,
                horizontal_allocator=physics.horizontal_allocator,
            )
            if integrator.resident_loads:
                integrator.seed_release_motors()

        initial_setup.initial_depth_runtime.release_actuator_seed = seed_release_actuators

    if (args.sitl and not plant_replay_direct_rcout
            and os.environ.get("UUV_SITL_TICK_CLOCK") == "1"):
        from physics.sitl_clock import tick_time
        if initial_setup.model.opt.timestep != .0005:
            raise ValueError("UUV_SITL_TICK_CLOCK requires the 2 kHz plant")
        integrator._tick_time = tick_time
        print("[physics] SITL clock on the 2 kHz tick grid", flush=True)
    if mode != "legacy":
        from sim.scheduling import attach
        bridge = control_setup.ros_bridge_runtime.get()
        attach(mode, args, initial_setup.model, bridge,
               plant_replay_direct_rcout, float(os.environ.get("SITL_SCHED_LOOP_RATE", "400")))
        if mode == "balanced":
            physics.thruster_actuator_runtime._batch_rotors = True
        if worker == "1":
            bridge.native_sensors._start_ping_worker(bridge)
        if dvl_worker == "1":
            bridge._dvl_worker = DvlWorker()
            print("[dvl] threaded A50 beams and velocity enabled", flush=True)
    step_runtime = SimulationStepRuntime(
        mujoco=integrator,
        model=initial_setup.model,
        data=initial_setup.data,
        sitl_enabled=bool(args.sitl),
        plant_replay_direct_rcout=plant_replay_direct_rcout,
        sitl_allow_direct_cmd=control_setup.sitl_allow_direct_cmd,
        command_state=control_setup.command_state,
        sitl_servo_runtime=physics.sitl_servo_runtime,
        thr_target=physics.thr_target,
        sitl_servo_timeout_s=physics.sitl_servo_timeout_s,
        sitl_servo_pwm_values=physics.sitl_servo_pwm_values,
        initial_depth_hold=initial_setup.initial_depth_hold,
        initial_depth_hold_auto_release=initial_setup.initial_depth_hold_auto_release,
        get_ros_bridge=control_setup.ros_bridge_runtime.get,
        release_initial_depth_hold=control_setup.release_initial_depth_hold,
        process_pending_initial_depth_release=control_setup.process_pending_initial_depth_release,
        thruster_update_due=physics.thruster_update_due,
        spin_ros_once=control_setup.ros_bridge_runtime.spin_once,
        apply_direct_command_targets=physics.apply_direct_command_targets,
        update_thruster_forces=physics.update_thruster_forces,
        update_propeller_visuals=physics.update_propeller_visuals,
        apply_initial_depth_hold=initial_setup.apply_initial_depth_hold,
        apply_underwater_wrench=physics.apply_underwater_wrench,
        emit_thruster_debug=physics.emit_thruster_debug,
        enforce_descent_contract=physics.enforce_descent_contract,
        publish_ros_once=publish_ros_once,
        publish_qgc_video_once=publish_qgc_video_once,
    )
    if getattr(args, "arm", None) is not None:
        from uuv_mujoco.station_payload import Payload
        step_runtime.payload = Payload(args.arm, step_runtime, physics, integrator)
    return RunnerStepSetup(
        step_runtime=step_runtime,
        run_step=step_runtime.run_step,
        publish_ros_once=publish_ros_once,
        publish_qgc_video_once=publish_qgc_video_once,
        viewer_key_callback=viewer_key_callback,
    )


def _host_loads(args, physics):
    """Choose load ownership before creating the MJWarp solver. Never retry a failed step."""
    setup = getattr(args, "setup", None)
    wrench = getattr(physics, "underwater_wrench_runtime", None)
    if getattr(wrench, "planar_fluid_memory", None) is not None:
        # Only host custom hydrodynamics evaluates this state. Direct forces
        # and CPU fluid laws, including R147, bypass that calculation.
        if (getattr(setup, "direct_force_dt", None) is not None or wrench.cpu_fluid is not None
                or not wrench.use_custom_hydrodynamics):
            raise ValueError("Planar fluid memory requires custom host hydrodynamics "
                             "without direct forces, R147 or a CPU fluid backend")
        return True
    from physics.warp_vehicle_hull import HOST_WRENCH_HOOKS

    direct = getattr(setup, "direct_force_dt", None) is not None
    # Host paths that skip a term: direct forces skip motors and water loads,
    # CPU fluid laws skip water loads, and the disk needs custom hydrodynamics.
    bypassed = [key for key in HOST_WRENCH_HOOKS
                if getattr(wrench, key, None) is not None
                and (direct or wrench.cpu_fluid is not None
                     or key == "transverse_disk" and not wrench.use_custom_hydrodynamics)]
    if direct and getattr(getattr(physics, "thruster_actuator_runtime", None), "axial_disk", None) is not None:
        bypassed.append("axial_disk")
    if bypassed:
        raise ValueError("No load path evaluates " + ", ".join(bypassed) + " with this configuration")
    if direct:
        return True
    if getattr(args, "vehicle", None) == "custom":
        return True
    actuator = physics.thruster_actuator_runtime
    dynamics = getattr(wrench.hydrodynamics, "hull_dynamics", None)
    # R147 binding validates the complete six-motor rig even for a generated
    # open-water replay scene. Its Loads instance supplies parameters only.
    if getattr(dynamics, "coupled", None) is not None:
        return False
    if (getattr(args, "external_scene", False) or getattr(wrench, "coupled_inertia", None) is not None
            or wrench.cpu_fluid is not None):
        return True
    if not wrench.use_custom_hydrodynamics or wrench.model.opt.density or wrench.model.opt.viscosity:
        return True
    # The resident kernels name what they cannot evaluate; host loads keep it.
    from physics.warp_t200 import unsupported_t200_features
    from physics.warp_vehicle_hull import unsupported_hull_features
    if unsupported_t200_features(actuator) or unsupported_hull_features(wrench):
        return True
    if setup is not None:
        return args.profile.startswith("bluerov2_dfki_")
    # The calibrated DFKI laws include pitch and per-motor corrections.
    # External profiles may also supply dynamic forces or component hydrostatics.
    profiles = Path(__file__).resolve().parents[2] / "config/sim_profiles_bluerov2.json"
    return (Path(args.profile_file).resolve() != profiles
            or args.profile.startswith("bluerov2_dfki_"))


def _seed_release_actuators_enabled(plant_replay_direct_rcout: bool) -> bool:
    if not plant_replay_direct_rcout:
        return False
    value = os.environ.get("UUV_REAL_START_SEED_THRUSTER_STATE", "").strip().lower()
    return value in {"1", "true", "yes", "on"}


__all__ = ["RunnerStepSetup", "create_runner_step_setup"]
