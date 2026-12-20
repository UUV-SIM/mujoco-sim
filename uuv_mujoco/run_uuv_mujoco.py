"""Main runtime for the UUV MuJoCo simulator.

The script keeps simulation, controls, calibration, validation, and optional
ROS2 publishing in a single entrypoint so that model tuning is reproducible.
"""

from contextlib import contextmanager
import faulthandler
import os
import signal
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import mujoco
import numpy as np

from physics.engines import _use_cuda_graph, select_engine
from sim.runtime.cli import build_runner_parser
from sim.runtime.control_bridge_setup import create_runtime_control_bridge_setup
from sim.runtime.env import env_flag as _env_flag
from sim.runtime.env import env_float as _env_float
from sim.runtime.parsing import to_float_array as _to_float_array
from sim.runtime.parsing import to_float_matrix as _to_float_matrix
from sim.runtime.ros_transport import ros_transport
from sim.runtime.runner_initial_setup import load_runner_initial_setup
from sim.runtime.runner_loop_setup import run_configured_simulation_loop
from sim.runtime.runner_physics_setup import create_runner_physics_setup
from sim.runtime.runner_profile_setup import load_runner_profile_setup
from sim.runtime.runner_step_setup import create_runner_step_setup

BASE_DIR = Path(__file__).resolve().parent
SCENES_DIR = BASE_DIR / "scenes"
CONFIG_DIR = BASE_DIR / "config"

MODEL_PATH = SCENES_DIR / "bluerov2_research_pool_scene.xml"
PROFILE_PATH = CONFIG_DIR / "sim_profiles_bluerov2.json"
THRUSTER_PERF_PATH = CONFIG_DIR / "thruster_performance.json"


def build_parser():
    return build_runner_parser(
        scenes_dir=SCENES_DIR,
        profile_path=PROFILE_PATH,
        thruster_perf_path=THRUSTER_PERF_PATH,
        config_dir=CONFIG_DIR,
    )


def assembly_profile(args, setup, config=None):
    """Compile the same scene and parameters for SITL, finite and batched runs."""
    from uuv_mujoco.subsea.scene import build

    args.profile = setup.resolve_profile(args.profile, args.engine, args.device)
    args.setup = setup
    args.no_ping360 = setup.sonar != "ping360"
    args.assembly = build(config if config is not None else setup.scene_config(), profile=args.profile)
    selected = load_runner_profile_setup(args, env_get=os.environ.get, env_flag=_env_flag)
    selected.sim_profile["current_world"] = list(setup.current)
    return selected


def main() -> None:
    """Parse CLI options, initialize runtime state, and execute selected mode."""
    _install_debug_traceback_signal()
    parser = build_parser()
    args = parser.parse_args()
    if args.steps is not None and (not args.headless or args.steps < 1):
        parser.error("--steps requires --headless and a positive count")
    if args.ros2_mavros_compat and not args.ros2:
        parser.error("--ros2-mavros-compat requires --ros2")
    if args.unpaced and (not args.headless or not args.steps or args.sitl):
        parser.error("--unpaced requires --headless --steps N without SITL")
    if args.station_loadout:
        import json
        if (args.vehicle != "bluerov2_standard" or args.vehicle_manifest or args.pwm_layout != "standard"
                or args.ros2
                or Path(args.scene).resolve() != MODEL_PATH or args.fluid_model not in ("legacy", "current")):
            parser.error("Station assemblies require the bundled vehicle, native sensors and custom hydrodynamics")
        sys.path.insert(1, str(BASE_DIR.parent))
        from uuv_mujoco.station_setup import Setup
        try:
            setup = Setup.parse(json.loads(args.station_loadout))
            if args.engine == "newton" and (args.device != "cpu" or setup != Setup()):
                parser.error("Stock Newton supports only the default Standard pool on CPU")
            profile_setup = assembly_profile(args, setup)
        except ValueError as error:
            parser.error(str(error))
    else:
        profile_setup = load_runner_profile_setup(args, env_get=os.environ.get, env_flag=_env_flag)
    if profile_setup.listed_profiles:
        return

    args.engine = select_engine(args, replay=profile_setup.plant_replay_direct_rcout)
    try:
        args.cuda_graph = _use_cuda_graph(args.engine, args.device, args.cuda_graph)
    except ValueError as error:
        parser.error(str(error))
    print(f"[physics] engine={args.engine} mujoco={mujoco.__version__} device={args.device}", flush=True)
    with ros_transport(args.ros2):
        if not args.station_loadout:
            _run(args, profile_setup)
            return
        with TemporaryDirectory(prefix="station-") as folder:
            path = Path(folder) / "assembly.xml"
            path.write_text(args.assembly.xml)
            args.scene = str(path)
            print(f"[assembly] {args.setup} hash={args.assembly.digest} "
                  f"hydro={profile_setup.sim_profile.get('profile_note')}", flush=True)
            _run(args, profile_setup)


def _run(args, profile_setup, *, loop=None, batch_factory=None):
    with open_runtime(args, profile_setup, batch=batch_factory is not None) as resources:
        run = batch_factory if batch_factory is not None else loop or run_configured_simulation_loop
        return run(**resources)


@contextmanager
def open_runtime(args, profile_setup, *, batch=False):
    """Share initialization and shutdown across live, interactive and finite loops."""
    initial_setup = load_runner_initial_setup(
        args=args,
        mujoco_module=mujoco,
        sim_profile=profile_setup.sim_profile,
        uuv_run_mode=profile_setup.uuv_run_mode,
        env_float=_env_float,
        env_flag=_env_flag,
        env_get=os.getenv,
        to_float_array=_to_float_array,
        to_float_matrix=_to_float_matrix,
    )
    if getattr(args, "setup", None) is not None:
        from uuv_mujoco.station_payload import prepare_arm
        args.arm = prepare_arm(args, initial_setup, profile_setup.sim_profile)
    control_setup = create_runtime_control_bridge_setup(
        args=args,
        model=initial_setup.model,
        data=initial_setup.data,
        initial_depth_hold=initial_setup.initial_depth_hold,
        initial_depth_runtime=initial_setup.initial_depth_runtime,
        initial_runtime_state=initial_setup.initial_runtime_state,
        water_surface_z=initial_setup.water_surface_z,
        scene_fluid_density=initial_setup.scene_fluid_density,
        base_origin_world=initial_setup.base_origin_world,
        bar30_depth_now_m=initial_setup.bar30_depth_now_m,
        world_qpos_adr=initial_setup.world_qpos_adr,
        env_flag=_env_flag,
        env_float=_env_float,
    )
    try:
        physics_setup = create_runner_physics_setup(
            args=args,
            mujoco_module=mujoco,
            np_module=np,
            config_dir=CONFIG_DIR,
            sim_profile=profile_setup.sim_profile,
            perf_cfg=profile_setup.perf_cfg,
            initial_setup=initial_setup,
            control_setup=control_setup,
            plant_replay_direct_rcout=profile_setup.plant_replay_direct_rcout,
            env_float=_env_float,
            env_flag=_env_flag,
            to_float_array=_to_float_array,
            log=lambda message: print(message, flush=True),
        )
        if getattr(args, "setup", None) is not None:
            # Profile selection moved the CoB after the initial forward pass.
            mujoco.mj_fwdPosition(initial_setup.model, initial_setup.data)
            mujoco.mj_fwdVelocity(initial_setup.model, initial_setup.data)
        if batch:
            # A batch owns its solver, controllers and clocks. Do not construct
            # a live integrator or park its arm on the shared model first.
            yield dict(args=args, initial_setup=initial_setup, physics_setup=physics_setup)
            return
        step_setup = create_runner_step_setup(
            args=args,
            mujoco_module=mujoco,
            initial_setup=initial_setup,
            control_setup=control_setup,
            physics_setup=physics_setup,
            plant_replay_direct_rcout=profile_setup.plant_replay_direct_rcout,
        )
        bridge = control_setup.ros_bridge_runtime.get()
        runtime = step_setup.step_runtime
        if getattr(args, "setup", None) is not None:
            runtime.contact_counts = dict(steps=0, contact_steps=0, max_contacts=0)
            if getattr(args.setup, "legacy_dt", None) is not None:
                from uuv_mujoco.subsea.plant import attach_legacy
                attach_legacy(args, initial_setup, runtime)
        if args.sitl and args.zenoh and getattr(getattr(bridge, "_plant_link", None), "render", False):
            if str(BASE_DIR.parent) not in sys.path:
                sys.path.insert(1, str(BASE_DIR.parent))
            from uuv_mujoco.station_setup import runtime_info

            info = runtime_info(args, profile_setup, runtime)
            bridge._plant_link.solver_counts = getattr(runtime, "contact_counts", None)
            if getattr(args, "setup", None) is not None:
                from uuv_mujoco.subsea.live_mission import LiveMission
                from uuv_mujoco.subsea.mission_runtime import CommonMissionPlant

                args.runtime_info = info
                if os.environ.get("UUV_RUN_ID"):
                    info["run"] = os.environ["UUV_RUN_ID"]
                plant = CommonMissionPlant(args, initial_setup, runtime, physics_setup.physics)
                runtime.live = LiveMission(plant, bridge, os.environ.get("UUV_RECORD_PATH"))
                info["run"] = plant.identity["run"]
            bridge.native_sensors.runtime_info = info
        # End a managed headless session at a step boundary. Interrupting a
        # Warp allocation can otherwise leave the solver half way through a tick.
        if args.headless and args.sitl and getattr(bridge, "_plant_link", None) is not None:
            signal.signal(signal.SIGINT, lambda *_: control_setup.stop_event.set())
        yield dict(
            args=args,
            mujoco_module=mujoco,
            initial_setup=initial_setup,
            control_setup=control_setup,
            physics_setup=physics_setup,
            step_setup=step_setup,
        )
    finally:
        try:
            if "runtime" in locals() and getattr(runtime, "live", None) is not None:
                runtime.live.close()
        finally:
            control_setup.ros_bridge_runtime.shutdown()


def _install_debug_traceback_signal() -> None:
    if os.environ.get("UUV_MUJOCO_FAULTHANDLER", "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    try:
        faulthandler.enable(all_threads=True)
        if hasattr(signal, "SIGUSR1"):
            faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)
            print("[runtime] SIGUSR1 traceback dump enabled", flush=True)
    except Exception as exc:
        print(f"[runtime] faulthandler setup skipped: {exc}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
