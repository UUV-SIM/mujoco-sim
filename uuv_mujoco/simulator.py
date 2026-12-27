"""Run a single local underwater vehicle, with one pilot and one physics clock."""
import argparse
import asyncio
import json
import os
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import signal
import sys

from .pilot import Options
from .station_session import Simulation
from .station_setup import Setup
from .subsea.__main__ import _record_options, _scene_options, resolve
from .viser_app import Console, VIEWER_MODES, _request_servo_stream


def parser(viewer="viser"):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    _scene_options(cli, station=True)
    cli.set_defaults(vehicle=None)
    cli.add_argument("--headless", action="store_true", help="Run this scene with the finite reference controller")
    _record_options(cli, required=False)
    cli.add_argument("--preset", choices=("pool", "subsea"), default="pool")
    cli.add_argument("--sonar", choices=("ping360", "echo", "off"))
    cli.add_argument("--viewer", choices=VIEWER_MODES, default=viewer)
    cli.add_argument("--station-log", type=Path, help="Create a private JSONL file of pilot and plant samples")
    cli.add_argument("--field-review", type=Path, help="Expose trusted local ECHO reports")
    cli.add_argument("--trace", type=Path, help="Open a recording read-only")
    cli.add_argument("--reference", type=Path, help="Local time-aligned RTX footage")
    cli.add_argument("--no-camera", action="store_true")
    cli.add_argument("--water", choices=("coastal", "clear", "dark"), default="coastal")
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=None)
    cli.add_argument("--calibration-only", action="store_true")
    return cli


def _read_sensor_layout(path: Path) -> list:
    """Read a bounded local CLI input. Station requests carry values only."""
    limit = 65536
    try:
        if not path.is_file():
            raise ValueError("expected a regular file")
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("file exceeds 64 KiB")
        rows = json.loads(data.decode("utf-8"))
        if not isinstance(rows, list):
            raise ValueError("expected a JSON list")
        return rows
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid --sensor-layout {path}: {exc}") from exc


def selection(args):
    """Resolve the same physical options as a finite mission before opening sockets."""
    pool = args.preset == "pool"
    args.vehicle = args.vehicle or ("standard" if pool else "heavy")
    args.world = args.world or ("pool" if pool and args.task not in ("valve", "inspection") else None)
    if pool and args.task is None:
        args.task = "survey"
    if args.no_sonar and args.sonar not in ("off", None):
        raise ValueError("Choose a sonar or --no-sonar")
    sonar = "off" if args.no_sonar else args.sonar
    if sonar is None:
        sonar = "echo" if not pool or args.task == "inspection" else "ping360"
    args.no_sonar = sonar != "echo"
    cfg, echo = resolve(args)
    if args.jaw_contact and cfg.tool == "none":
        raise ValueError("Jaw contact requires a manipulator")
    if sonar == "ping360":
        cfg = replace(cfg, live_instruments=True, ping360=True)
    if args.sensor_layout is not None:
        if args.calibration_only:
            raise ValueError("Calibration-only mode has no sensor mounts.")
        cfg = replace(cfg, sensor_mounts=_read_sensor_layout(args.sensor_layout))
    setup = Setup.from_scene(cfg, echo)
    if args.controller == "direct-force":
        setup = replace(setup, direct_force_dt=cfg.dt)
    args.echo = echo
    args.requested_profile = args.profile
    args.profile = setup.resolve_profile(args.requested_profile, args.engine, args.device)
    return setup


def main(argv=None, *, viewer="viser"):
    argv = list(sys.argv[1:] if argv is None else argv)
    flags = {x.split("=", 1)[0] for x in argv if x.startswith("--")}
    cli = parser(viewer)
    args = cli.parse_args(argv)
    try:
        if args.trace is not None:
            allowed = {"--port", "--trace", "--viewer", "--no-camera", "--water", "--field-review", "--reference"}
            if flags - allowed:
                cli.error("Playback uses the recorded scene and physics. Remove live options.")
            return launch(args, None, cli)
        setup = selection(args)
        if args.headless:
            if flags & {"--viewer", "--port", "--field-review", "--calibration-only", "--station-log",
                        "--reference", "--no-camera", "--water"}:
                cli.error("Station options require an interactive run")
            if args.save_echo and (args.echo is None or args.out is None):
                cli.error("Saving ECHO requires an imager and an output directory")
            if (args.open_jaws or args.disable_contact) and setup.tool == "none":
                cli.error("Jaw controls require a manipulator")
            from .subsea.mission_runtime import execute_common

            cfg = setup.scene_config()
            if args.disable_contact:
                cfg = replace(cfg, jaw_contact=False)
            result = execute_common(cfg, args.out, args.echo, save_echo=args.save_echo, grip=not args.open_jaws,
                                    engine=args.engine, device=args.device, physics_profile=args.profile,
                                    cuda_graph=args.cuda_graph, controller=args.controller)
            print(json.dumps(result, indent=2, allow_nan=False), flush=True)
            return 0 if result["pass"] else 1
        if args.out or args.open_jaws or args.disable_contact or args.save_echo:
            cli.error("Recording and negative controls require --headless")
    except KeyboardInterrupt:
        return 130
    except ValueError as exc:
        cli.error(str(exc))
    return launch(args, setup, cli)


def station_endpoints():
    """Reserve two disjoint sets for the current and staged local benches."""
    value = os.environ.get("UUV_STATION_BASE_PORT")
    if value is None:
        return dict(instance=75, sdk_port=14642, sim_port=9106, zenoh_port=7550)
    base = int(value)
    if not 1024 <= base <= 65528:
        raise ValueError("UUV_STATION_BASE_PORT needs eight consecutive unprivileged ports")
    return dict(instance=180, sdk_port=base, sim_port=base + 2, zenoh_port=base + 6)


def station_port(port):
    """Select adjacent loopback ports for the station and the 3D viewer."""
    if port == 0:
        import socket

        for _ in range(20):
            with socket.socket() as station, socket.socket() as viewer:
                station.bind(("127.0.0.1", 0))
                candidate = station.getsockname()[1]
                if candidate >= 65535:
                    continue
                try:
                    viewer.bind(("127.0.0.1", candidate + 1))
                except OSError:
                    continue
                return candidate
        raise ValueError("No adjacent loopback ports available")
    if not 1 <= port < 65535:
        raise ValueError("Choose a valid port below 65535")
    return port


async def run_station(args, setup):
    """Own the shared console and release the active bench even after a reset."""
    from contextlib import ExitStack
    from .physics.engines import _use_cuda_graph

    port = station_port(args.port)
    if args.trace is not None:
        from .viser_app import replay_console

        console = replay_console(args.trace, port, args.viewer, field_review=args.field_review,
                                 reference=args.reference, no_camera=args.no_camera, water=args.water)
        return await console.run()
    if args.calibration_only:
        return await Console(None, port, offline=True).run()
    graph = _use_cuda_graph(args.engine, args.device, args.cuda_graph)
    options = Options(engine=args.engine, profile=args.requested_profile, device=args.device, cuda_graph=graph,
                      **station_endpoints(), report=Path(f"logs/viser-{args.engine}.json"))
    console = Console(None, port, viewer_mode=args.viewer, field_review=args.field_review,
                      reference=args.reference, no_camera=args.no_camera, water=args.water)
    with ExitStack() as resources:
        if args.station_log:
            console.station_log = resources.enter_context(args.station_log.open("x", buffering=1))
        console.simulation = Simulation(options, _request_servo_stream, setup)
        console.pilot = console.simulation.pilot
        console.scene_path = console.simulation.path
        try:
            await console.run()
        finally:
            console.simulation.close()


def launch(args, setup, parser):
    if args.calibration_only and args.station_log:
        parser.error("A station log needs an active simulation")
    if not args.calibration_only and args.viewer == "viser" and find_spec("viser") is None:
        parser.error("Install the optional web 3D client with make viser-setup")

    async def serve():
        # Cancel at an await boundary so signal delivery cannot unwind an
        # arbitrary callback, native renderer or worker cleanup operation.
        loop = asyncio.get_running_loop()
        owner = asyncio.current_task()

        def shutdown():
            if not owner.cancelling():
                owner.cancel()

        loop.add_signal_handler(signal.SIGTERM, shutdown)
        try:
            await run_station(args, setup)
        finally:
            loop.remove_signal_handler(signal.SIGTERM)

    try:
        asyncio.run(serve())
    except ValueError as exc:
        parser.error(str(exc))
    except (asyncio.CancelledError, KeyboardInterrupt):
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
