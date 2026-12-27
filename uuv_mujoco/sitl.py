"""Run BlueROV2, ArduSub SITL and MAVSDK without a ROS installation."""

import argparse
from importlib.util import find_spec
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

from .mavsdk_client import connect_ardusub

ROOT = Path(__file__).resolve().parents[1]
ARDUPILOT = ROOT / "thirdparty/ardupilot"


def _stop(process, *, group=False):
    if process.poll() is not None:
        return
    if group:
        # The ROS wrapper can start its own local router in this process group.
        os.killpg(process.pid, signal.SIGINT)
    else:
        process.terminate()
    try:
        process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        if group:
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


def _ports(sdk_port, sim_port):
    ports = (sdk_port, sim_port, sim_port + 1)
    if len(set(ports)) != 3 or not all(1 <= n <= 65535 for n in ports):
        raise ValueError("MAVSDK and the two JSON ports must be valid and distinct")
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as exc:
                raise RuntimeError(f"UDP {port} is already in use") from exc


def _session_options(sim_args, ros2):
    """Split managed flags from simulator flags, including custom Zenoh ports."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--sitl-instance", type=int, default=72)
    parser.add_argument("--zenoh", action="store_true")
    parser.add_argument("--zenoh-port", type=int, default=7448)
    parser.add_argument("--zenoh-manual", action="store_true")
    options, forwarded = parser.parse_known_args(sim_args)
    if not 0 <= options.sitl_instance <= 255:
        raise ValueError("--sitl-instance must be in [0,255]")
    if options.zenoh_manual and not options.zenoh:
        raise ValueError("--zenoh-manual requires --zenoh")
    if options.zenoh:
        if ros2 or "--ros2" in forwarded:
            raise ValueError("Select --zenoh or --ros2")
        if not 1 <= options.zenoh_port <= 65535:
            raise ValueError("Invalid --zenoh-port")
        forwarded.extend(["--zenoh", "--zenoh-port", str(options.zenoh_port)])
    from .physics.engines import DEFAULT_ENGINE, ENGINES, _use_cuda_graph
    device_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    device_parser.add_argument("--engine", choices=ENGINES, default=DEFAULT_ENGINE)
    device_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    device_parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=None)
    try:
        selected, _ = device_parser.parse_known_args(forwarded)
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from exc
    options.engine = selected.engine
    options.device = selected.device
    options.cuda_graph = _use_cuda_graph(selected.engine, selected.device, selected.cuda_graph)
    return options, forwarded


def _firmware(ardupilot_root=None):
    """Return the ArduSub binary and its default parameters."""
    root = Path(ardupilot_root or os.environ.get("ARDUPILOT_ROOT") or ARDUPILOT).expanduser().resolve()
    binary = root / "build/sitl/bin/ardusub"
    defaults = root / "Tools/autotest/default_params/sub.parm"
    if not binary.is_file() or not defaults.is_file():
        raise FileNotFoundError(
            f"Expected {binary} and {defaults}. Fetch the thirdparty/ardupilot submodule and build ArduSub "
            "as described in docx/validation/blue-standard-release.md, or set ARDUPILOT_ROOT to a built checkout"
        )
    return binary, defaults


@contextmanager
def simulation(ardupilot_root=None, *, sdk_port=14540, sim_port=9002, ros2=False,
               qgc=False, sim_args=(), record_path=None):
    """Yield a MAVSDK client and Newton SolverMuJoCo process for one local SITL run.

    Without ardupilot_root, use ARDUPILOT_ROOT or the submodule in thirdparty.
    In sim_args, --zenoh adds MAVSDK heartbeat telemetry to the sensor peer.
    Add --zenoh-manual only for same-host manual control. For parallel runs
    assign unique --sitl-instance, --zenoh-port, sdk_port and sim_port values.
    """
    options, sim_args = _session_options(sim_args, ros2)
    if find_spec("mavsdk") is None:
        raise RuntimeError("Install the native MAVSDK bindings with make sitl-setup")
    binary, defaults = _firmware(ardupilot_root)
    for arg in sim_args:
        if arg != "--sitl-mixer" and arg.startswith(("--sitl", "--unpaced", "--ros2-mavros-compat", "--ros2-real-pkg-compat")):
            raise ValueError(f"{arg} conflicts with the managed MAVSDK session")
    _ports(sdk_port, sim_port)
    if qgc and 14550 in (sim_port, sim_port + 1, sdk_port):
        raise ValueError("UDP 14550 is reserved for QGroundControl")
    logs = Path(os.environ.get("UUV_SITL_LOG_DIR", ROOT / "logs" / "sitl"))
    logs.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=logs, prefix="session-"))
    print(f"[sitl] firmware logs: {work}", flush=True)
    if "--station-loadout" in sim_args:
        import json
        from .station_setup import Setup
        from .station_propulsion import FRAMES, mapping

        if ros2 or not options.zenoh_manual or "--render-frames" not in sim_args:
            raise ValueError("A station loadout needs a managed local pilot")
        setup = Setup.parse(json.loads(sim_args[sim_args.index("--station-loadout") + 1]))
        frame, label = FRAMES[setup.vehicle]
        count = len(mapping(setup)[2])
        # Keep overrides private to this SITL process. The supplied sub.parm
        # assigns output 8 to a camera servo, which would displace motor 8.
        overrides = [f"FRAME_CONFIG {frame}"]
        overrides.extend(f"SERVO{i}_FUNCTION {32+i}" for i in range(1, count+1))
        local = work / "station.parm"
        local.write_text(defaults.read_text() + "\n" + "\n".join(overrides) + "\n")
        defaults = local
        print(f"[sitl] {label} FRAME_CONFIG={frame} motors={count}", flush=True)
    with ExitStack() as cleanup:
        log = cleanup.enter_context((work / "ardusub.log").open("w"))
        fcu = subprocess.Popen([
            str(binary), "-I", str(options.sitl_instance), "--model", "JSON",
            # Keep the default horizontal site and heading but put the water surface at MSL.
            "--home=-35.363262,149.165237,0,353", "--sim-address", "127.0.0.1",
            "--sim-port-out", str(sim_port), "--sim-port-in", str(sim_port + 1),
            f"--serial0=udpclient:127.0.0.1:{sdk_port}",
            "--serial1=udpclient:127.0.0.1:14550" if qgc else "--serial1=none",
            "--serial2=none", "--defaults", str(defaults),
        ], cwd=work, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        cleanup.callback(_stop, fcu)
        runner = (["bash", "ros2/run.bash"] if ros2 else
                  [sys.executable, "uuv_mujoco/run_uuv_mujoco.py"])
        # Keep JSON PWM distinct from the FCU heartbeat used to accept it.
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        cleanup.callback(parent.close)
        cleanup.callback(child.close)
        parent.setblocking(False)
        render = "--render-frames" in sim_args
        sim_args = [a for a in sim_args if a != "--render-frames"]
        runner.extend([
            "--sitl", "--sitl-ip", "127.0.0.1", "--sitl-port", str(sim_port),
            "--sitl-send-port", str(sim_port + 1), "--sitl-mavlink-endpoint", "none",
            "--ros2-sensor-hz", "100", "--thruster-loop-hz", "100", *sim_args,
        ])
        env = dict(os.environ, UUV_LOCAL_PLANT_FD=str(child.fileno()), UUV_LOCAL_RENDER=str(int(render)))
        if "--station-loadout" in sim_args:
            env["ROS2_UUV_SITL_LOOPBACK_ONLY"] = "1"
        if record_path is not None:
            env.update(UUV_RECORD_PATH=str(record_path.resolve()), UUV_RUN_ID=record_path.name)
        sim = subprocess.Popen(runner, cwd=ROOT, start_new_session=True, pass_fds=(child.fileno(),),
           env=env)
        child.close()
        cleanup.callback(_stop, sim, group=True)
        # First-use CUDA compilation can delay the first JSON reply for minutes.
        # This affects startup only. Heartbeat freshness and control timeouts stay fixed.
        connection = connect_ardusub(sdk_port, timeout=240. if options.device == "cuda" else 60.)
        sub = cleanup.enter_context(connection)
        sub._plant_socket = parent
        if "--station-loadout" in sim_args:
            from mavsdk.plugins.param import Param

            parameters = Param(sub.system)
            actual = parameters.get_param_int("FRAME_CONFIG")
            outputs = tuple(parameters.get_param_int(f"SERVO{i}_FUNCTION") for i in range(1, count+1))
            if actual != frame or outputs != tuple(range(33, 33+count)):
                raise RuntimeError(f"ArduSub frame or motor assignment mismatch: {actual}, {outputs}")
            print(f"[sitl] confirmed FRAME_CONFIG={actual} servo_functions={outputs}", flush=True)
        if fcu.poll() is not None or sim.poll() is not None:
            raise RuntimeError(f"Startup failed, check {work}/ardusub.log and simulator output")
        if options.zenoh:
            from .zenoh_vehicle import vehicle_link
            cleanup.enter_context(vehicle_link(sub, options.zenoh_port, manual=options.zenoh_manual))
        yield sub, sim


def main():
    """Launch the managed local simulator or run a finite link check."""
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Additional flags: --sitl-instance N (72), --zenoh [--zenoh-port N (7448)] "
               "[--zenoh-manual (local manual input, disabled by default)]",
    )
    parser.add_argument("--ardupilot-root", help="ArduPilot checkout with a SITL build (ARDUPILOT_ROOT or thirdparty/ardupilot)")
    parser.add_argument("--sdk-port", type=int, default=14540)
    parser.add_argument("--sim-port", type=int, default=9002)
    parser.add_argument("--ros2", action="store_true", help="Add the optional ROS sensor bridge")
    parser.add_argument("--qgc", action="store_true", help="Also route telemetry to localhost UDP 14550")
    parser.add_argument("--check", action="store_true", help="Check telemetry and command ACK, then exit")
    args, extra = parser.parse_known_args()
    if args.check and "--zenoh-manual" in extra:
        parser.error("--check does not accept manual input")
    if args.check and "--headless" not in extra:
        extra.append("--headless")
    try:
        _firmware(args.ardupilot_root)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    with simulation(args.ardupilot_root, sdk_port=args.sdk_port, sim_port=args.sim_port,
                    ros2=args.ros2, qgc=args.qgc, sim_args=extra) as (sub, sim):
        status = sub.read("HEARTBEAT")
        print(f"[mavsdk] ArduSub system={sub.system.get_system_id()} "
              f"mode={status['custom_mode']} armed={bool(status['base_mode'] & 128)}", flush=True)
        if args.check:
            sub.read("ATTITUDE")
            servos = sub.read("SERVO_OUTPUT_RAW")
            sub.check_link()
            if sim.poll() is not None:
                raise RuntimeError("Newton SolverMuJoCo exited before the MAVSDK check completed")
            print(f"[mavsdk] ATTITUDE, servo1={servos['servo1_raw']}, COMMAND_ACK=ACCEPTED", flush=True)
            return
        while sim.poll() is None:
            if not sub.system.is_connected():
                raise ConnectionError("ArduSub connection lost")
            time.sleep(0.25)
        if sim.returncode:
            raise SystemExit(sim.returncode)


if __name__ == "__main__":
    def _interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _interrupt)
    try:
        main()
    except KeyboardInterrupt:
        pass
