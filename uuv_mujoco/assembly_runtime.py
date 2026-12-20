"""Run a composed station scene locally without a GUI, ROS or firmware."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .station_setup import Setup


@contextmanager
def _runner_imports():
    # The script entry point uses top-level physics, bridge and sim imports.
    path = str(Path(__file__).resolve().parent)
    sys.path.insert(0, path)
    try:
        import run_uuv_mujoco
        yield run_uuv_mujoco
    finally:
        sys.path.remove(path)


def advance_assembly(runtime, set_targets):
    """Use the live motor clock, including its single integration step at startup."""
    from sim.runtime.simulation_step_physics import apply_common_step_physics

    due, dt = runtime.thruster_update_due()
    if due:
        set_targets()
    apply_common_step_physics(runtime, is_paused=False, thruster_due=due,
                              thruster_dt=dt, auto_release_initial_hold=True)


def run_assembly(config, loop, *, engine="newton-mujoco", device="cpu",
                 profile="bluerov2_cfd", mounts=False, batch=False):
    """Run a finite operation using scoped assembly resources."""
    with open_assembly(config, engine=engine, device=device, profile=profile, mounts=mounts, batch=batch) as env:
        return loop(**env)


@contextmanager
def open_assembly(config, *, engine="newton-mujoco", device="cpu",
                  profile="bluerov2_cfd", mounts=False, batch=False, cuda_graph=None, echo=None):
    """Own scene, controller resources and temporary files for one local run."""
    if engine not in ("mujoco", "newton-mujoco", "newton", "legacy"):
        raise ValueError("Unknown assembly solver")
    if batch and (engine != "newton-mujoco" or device != "cuda"):
        raise ValueError("Resident batches require CUDA SolverMuJoCo")
    if not config.live_instruments or (engine != "legacy" and config.dt != .0005):
        raise ValueError("The shared runtime requires the station's 2 kHz assembly")
    setup = Setup.from_scene(config, echo)
    if engine == "newton" and setup != Setup():
        raise ValueError("The original Newton solver supports the stock scene only")
    if engine == "legacy":
        setup = replace(setup, legacy_dt=config.dt)
    with _runner_imports() as runner, TemporaryDirectory(prefix="uuv-assembly-") as folder:
        graph = runner._use_cuda_graph(engine, device, cuda_graph)
        args = runner.build_parser().parse_args([
            "--headless", "--engine", "mujoco" if engine == "legacy" else engine, "--device", device,
            "--profile", profile, "--thruster-loop-hz", "100"])
        args.cuda_graph = graph
        args.device_mounts = mounts
        selected = runner.assembly_profile(args, setup, config)
        path = Path(folder) / "scene.xml"
        path.write_text(args.assembly.xml)
        args.scene = str(path)
        with runner.open_runtime(args, selected, batch=batch) as env:
            if not batch:
                from .station_setup import runtime_info
                args.runtime_info = runtime_info(args, selected, env["step_setup"].step_runtime)
            yield env
