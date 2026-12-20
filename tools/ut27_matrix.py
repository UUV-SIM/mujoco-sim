"""Run isolated assembly cases through the shared headless physics runtime."""
import argparse
from dataclasses import asdict, replace
import gc
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from uuv_mujoco.station_setup import Setup
from uuv_mujoco.physics.engines import DEFAULT_ENGINE
from uuv_mujoco.sim.runtime.physics_step_guard import solver_contacts
from uuv_mujoco.subsea.scene import WORLDS
from uuv_mujoco.assembly_runtime import advance_assembly, run_assembly
from tools.assembly_observer import AssemblyObserver


def combinations():
    for vehicle, world, sonar, dvl in itertools.product(
            ('standard', 'heavy', 'scout'), WORLDS, ('off', 'echo', 'ping360'), (False, True)):
        for tool in (('none',) if vehicle == 'scout' else ('none', 'gripper', 'arm')):
            yield Setup(vehicle, tool, sonar, dvl, world)


def compare(first, second):
    return {key + '_max_abs': float(np.max(np.abs(np.asarray(first[key]) - np.asarray(second[key]))))
            for key in ('qpos', 'qvel', 'ctrl') if key in first and key in second}


def validate_sensors(setup, packets, end):
    """Detect missing, unexpected, stale and acausal sensor deliveries."""
    required = {"imu", "bar30"}
    if setup.dvl:
        required.add("dvl")
    if setup.sonar != "off":
        required.add(setup.sonar)
    if setup.tool != "none":
        required.add("tool")
    if {name for name, rows in packets.items() if rows} != required:
        raise ValueError("Unexpected or missing streams for the selected setup")
    for name in required:
        previous = -1.
        for seq, packet in enumerate(packets[name]):
            capture = packet["capture_s"]
            arrival = capture if name == "tool" else packet["arrival_s"]
            if not (0. <= capture <= arrival <= end + 1.e-8 and previous < capture):
                raise ValueError(f"Invalid {name} capture or delivery time")
            if name == "echo":
                from uuv_mujoco.bridge.assembly_observations import ECHO_MIN_DELAY
                if (packet.get("seq") != seq or packet.get("valid") is not True or not packet.get("jpeg")
                        or not capture < packet["wave_return_s"] <= arrival
                        or arrival - capture < ECHO_MIN_DELAY - 1.e-8 or packet["lost"]):
                    raise ValueError("Invalid ECHO frame or return time")
            previous = capture


def compare_pair(cpu, cuda):
    """Compare like-for-like ledgers. Report errors in SI without inventing thresholds."""
    if (cpu["status"] != "completed" or cuda["status"] != "completed"
            or (cpu["device_requested"], cpu["device_actual"]) != ("cpu", "cpu")
            or (cuda["device_requested"], cuda["device_actual"]) != ("cuda", "cuda:0")):
        raise ValueError("Expected completed CPU and CUDA trials")
    for key in ("setup", "steps", "dt", "seed", "initial_qpos", "initial_qvel", "input_sha256",
                "scene_digest", "profile_sha256", "motor_names"):
        if cpu[key] != cuda[key]:
            raise ValueError(f"Mismatched {key}")
    for key in ("engine", "actuators", "joint_fields"):
        if cpu.get(key) != cuda.get(key):
            raise ValueError(f"Mismatched {key}")
    steps, dt = cpu["steps"], cpu["dt"]
    n = len(cpu["motor_names"])
    if steps < 1 or dt != .0005 or n != len(Setup.parse(cpu["setup"]).labels):
        raise ValueError("Invalid runtime dimensions or clock")
    fields = dict(qpos=len(cpu["initial_qpos"]), qvel=len(cpu["initial_qvel"]), rpm=n, wrench=6,
                  ctrl=len(cpu.get("actuators", cpu["motor_names"])), contacts=0, time_s=0)
    delta = {}
    for key, width in fields.items():
        a, b = (np.asarray(row[key], dtype=float) for row in (cpu, cuda))
        expected = (steps, width) if width else (steps,)
        if a.shape != expected or b.shape != expected or not np.isfinite([a, b]).all():
            raise ValueError(f"Invalid {key} trace")
        if key == "time_s" and not np.allclose([a, b], np.arange(1, steps+1)*dt, rtol=0., atol=1.e-9):
            raise ValueError("Invalid simulation clock")
        delta[key] = a - b
    q = np.asarray([cpu["qpos"], cuda["qpos"]])[:, :, 3:7]
    lengths = np.linalg.norm(q, axis=2, keepdims=True)
    if not np.allclose(lengths, 1., atol=1.e-5, rtol=0.):
        raise ValueError("Invalid base orientation")
    a, b = q / lengths
    angle = 2 * np.arccos(np.clip(np.abs((a*b).sum(axis=1)), 0., 1.))
    def peak(x):
        return float(np.max(np.abs(x)))
    report = dict(position_peak_m=peak(np.linalg.norm(delta["qpos"][:, :3], axis=1)),
                  attitude_peak_rad=peak(angle), speed_component_m_s=peak(delta["qvel"][:, :3]),
                  angular_rate_component_rad_s=peak(delta["qvel"][:, 3:6]),
                  force_component_n=peak(delta["wrench"][:, :3]),
                  torque_component_nm=peak(delta["wrench"][:, 3:]), rpm=peak(delta["rpm"]),
                  contact_count_difference=peak(delta["contacts"]))
    actuators = cpu.get("actuators", cpu["motor_names"])
    report["controls"] = {name: peak(delta["ctrl"][:, i]) for i, name in enumerate(actuators)}
    report["joints"] = {name: [peak(delta["qpos"][:, qi]), peak(delta["qvel"][:, vi])]
                        for name, (qi, vi) in cpu.get("joint_fields", {}).items()}
    if "sensors" in cpu or "sensors" in cuda:
        for row in (cpu, cuda):
            validate_sensors(Setup.parse(row["setup"]), row.get("sensors", {}), steps * dt)
        report["sensors"] = compare_sensors(cpu["sensors"], cuda["sensors"])
    return report


def compare_sensors(first, second):
    """Distinguish packet cadence, validity, numeric readings and encoded images."""
    if first.keys() != second.keys():
        raise ValueError("Different sensor streams")
    report = {}
    for name in first:
        rows = first[name]
        if len(rows) != len(second[name]):
            raise ValueError(f"Different {name} packet counts")
        metrics = {"count": len(rows)}
        for left, right in zip(rows, second[name], strict=True):
            if left.keys() != right.keys():
                raise ValueError(f"Different {name} packet fields")
            for field, value in left.items():
                other = right[field]
                if name == "echo" and field == "profile":
                    # Capture settings identify the experiment. Ping360 profiles are numeric bins.
                    if (not isinstance(value, dict) or not value or value != other
                            or any(type(x) not in (int, float) or not np.isfinite(x)
                                   for profile in (value, other) for x in profile.values())):
                        raise ValueError("Invalid or different echo profile")
                    continue
                if field == "jpeg":
                    from base64 import b64decode
                    from io import BytesIO
                    from PIL import Image
                    value, other = (np.asarray(Image.open(BytesIO(b64decode(s))).convert("RGB")) for s in (value, other))
                if value is None or other is None or isinstance(value, bool):
                    if value != other:
                        raise ValueError(f"Different {name} {field} validity")
                    continue
                if np.shape(value) != np.shape(other):
                    raise ValueError(f"Different {name} {field} shape")
                if not np.size(value):
                    continue
                error = float(np.max(np.abs(np.asarray(value, float) - np.asarray(other, float))))
                if not np.isfinite(error) or (field in ("capture_s", "arrival_s") and error > 1.e-8):
                    raise ValueError(f"Invalid {name} {field} difference")
                metrics[field] = max(metrics.get(field, 0.), error)
        report[name] = metrics
    return report


def run_case(setup, device, steps, seed, sensors=False):
    if setup.direct_force_dt is not None:
        raise ValueError("The motor command matrix requires the T200 controller")

    def callback(*, args, step_setup, initial_setup, **kwargs):
        scene = args.assembly
        runtime = step_setup.step_runtime
        initial = initial_setup
        result = {'setup': asdict(setup), 'device_requested': device, 'seed': seed,
                  'scene_digest': scene.digest, 'steps': steps, 'qpos': [], 'qvel': [], 'ctrl': [], 'contacts': [], 'wrench': [], 'rpm': []}
        rng = np.random.default_rng(seed)
        if getattr(runtime, 'payload', None):
            runtime.payload.enable()
        names = sorted(runtime.thr_target)
        result['motor_names'] = names
        joints = [.1, -.1, .1, .1] if setup.tool == "arm" else None
        pwm = 1100 if setup.tool != "none" else 1500
        if getattr(runtime, "payload", None):
            runtime.payload.arm.command(joints, pwm=pwm)
        schedule = rng.uniform(-0.5, 0.5, (max(1, (steps + 19) // 20), len(names)))
        driver = runtime.mujoco
        resident = getattr(driver, "resident_cuda", False)
        cuda = resident or getattr(driver, "host_cuda", False)
        plant = driver.plant if resident else driver
        result["engine"] = DEFAULT_ENGINE
        result["device_actual"] = str(plant.device) if cuda else "cpu"
        result["load_device"] = "cuda" if resident else "cpu"
        result['dt'] = float(initial.model.opt.timestep)
        digest = hashlib.sha256(schedule.astype("<f8").tobytes())
        digest.update(json.dumps([names, setup.tool, joints, pwm]).encode())
        result["input_sha256"] = digest.hexdigest()
        config = hashlib.sha256(args.profile.encode())
        for path in (args.profile_file, args.thruster_perf_file):
            config.update(Path(path).read_bytes())
        result["profile_sha256"] = config.hexdigest()
        result["initial_qpos"] = initial.data.qpos.tolist()
        result["initial_qvel"] = initial.data.qvel.tolist()
        result["time_s"] = []
        result["actuators"] = [initial.model.actuator(i).name for i in range(initial.model.nu)]
        result["joint_fields"] = {
            initial.model.joint(i).name: [int(initial.model.jnt_qposadr[i]), int(initial.model.jnt_dofadr[i])]
            for i in range(1, initial.model.njnt)}
        if ((device == "cuda") != cuda or plant.solver.use_mujoco_cpu == cuda
                or (cuda and not plant.device.is_cuda)):
            raise RuntimeError("Requested solver is not the active integrator")
        observer = None
        if sensors:
            observer = AssemblyObserver(initial.model, setup, seed, arm=args.arm,
                                        device_sample=runtime.mujoco._sensor_sample if resident else None)

        inputs = iter(schedule)

        def set_targets():
            for name, value in zip(names, next(inputs), strict=True):
                runtime.thr_target[name] = float(value)

        try:
            for _ in range(steps):
                advance_assembly(runtime, set_targets)
                for key in ("qpos", "qvel", "ctrl"):
                    result[key].append(getattr(initial.data, key).tolist())
                result["time_s"].append(float(initial.data.time))
                result["contacts"].append(solver_contacts(driver, initial.data))
                result["wrench"].append(initial.data.xfrc_applied[initial.base_id].tolist())
                rpm = kwargs["physics_setup"].physics.thruster_actuator_runtime.rotor_rpm
                result["rpm"].append([rpm[name] for name in names])
                if observer is not None:
                    observer.runtime.publish(initial.data)
            if observer is not None:
                result["sensors"] = observer.packets
                validate_sensors(setup, observer.packets, initial.data.time)
        finally:
            if observer is not None:
                observer.runtime.shutdown()
        return result

    return run_assembly(replace(setup.scene_config(), seed=seed), callback, device=device, mounts=sensors)


def ledger_index(stream, expected):
    """Index offsets, never the full trajectory set, and require complete coverage."""
    offsets = {}
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            break
        fields = json.loads(line).get("setup")
        if isinstance(fields, dict) and "legacy_dt" in fields:
            if "direct_force_dt" in fields:
                raise ValueError("Ambiguous controller timestep in archived setup")
            fields["direct_force_dt"] = fields.pop("legacy_dt")
        setup = Setup.parse(fields)
        if setup in offsets:
            raise ValueError(f"Duplicate setup {setup}")
        offsets[setup] = offset
    if offsets.keys() != set(expected):
        raise ValueError("Unexpected or missing setups in ledger")
    return offsets


def compare_ledgers(paths, output, setups, *, sensors=False):
    """Match by setup rather than run order. Preserve failures in the report."""
    failures = 0
    with paths[0].open("rb") as cpu, paths[1].open("rb") as cuda:
        a, b = ledger_index(cpu, setups), ledger_index(cuda, setups)
        for setup in setups:
            cpu.seek(a[setup])
            cuda.seek(b[setup])
            left, right = json.loads(cpu.readline()), json.loads(cuda.readline())
            row = {"setup": asdict(setup), "engine": left.get("engine", "unrecorded")}
            try:
                if sensors and ("sensors" not in left or "sensors" not in right):
                    raise ValueError("Sensor-enabled trials required")
                row.update(metrics=compare_pair(left, right), status="compared",
                           steps=left["steps"], dt=left["dt"], seed=left["seed"],
                           input_sha256=left["input_sha256"], profile_sha256=left["profile_sha256"],
                           scene_digest=left["scene_digest"])
            except (ValueError, TypeError, KeyError, IndexError) as error:
                failures += 1
                row.update(status="error", error=str(error))
            output.write(json.dumps(row, allow_nan=False) + "\n")
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--device', choices=('cpu', 'cuda'))
    mode.add_argument('--compare', nargs=2, type=Path, metavar=('CPU', 'CUDA'))
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--seed', type=int, default=27)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--sensors', action='store_true')
    parser.add_argument('--dvl', choices=('on', 'off'))
    parser.add_argument('--sonar', choices=('off', 'echo', 'ping360'))
    parser.add_argument('--vehicle', choices=('standard', 'heavy', 'scout'))
    parser.add_argument('--tool', choices=('none', 'gripper', 'arm'))
    parser.add_argument('--world', choices=tuple(WORLDS))
    args = parser.parse_args()
    if args.steps < 1 or (args.limit is not None and args.limit < 1):
        parser.error('steps and limit must be positive')
    rows = (row for row in combinations() if all(value is None or getattr(row, field) == value
            for field, value in (('vehicle', args.vehicle), ('tool', args.tool), ('world', args.world),
                                 ('sonar', args.sonar), ('dvl', None if args.dvl is None else args.dvl == 'on'))))
    rows = list(itertools.islice(rows, args.limit)) if args.limit else list(rows)
    if not rows:
        parser.error("No supported configuration matches the selected filters")
    failures = 0
    with args.output.open('x') as output:
        if args.compare:
            if compare_ledgers(args.compare, output, rows, sensors=args.sensors):
                raise SystemExit(1)
            return
        for setup in rows:
            try:
                result = run_case(setup, args.device, args.steps, args.seed, args.sensors)
                result['max_abs_velocity'] = float(np.max(np.abs(result['qvel'])))
                result['finite'] = all(np.isfinite(result[key]).all() for key in
                                       ('qpos', 'qvel', 'ctrl', 'contacts', 'rpm', 'wrench', 'time_s'))
                result['status'] = 'completed' if result['finite'] else 'invalid'
            except Exception as error:
                result = {'setup': asdict(setup), 'device_requested': args.device, 'status': 'error',
                          'error': f'{type(error).__name__}: {error}'}
            if result['status'] != 'completed':
                failures += 1
            output.write(json.dumps(result, allow_nan=False) + '\n')
            output.flush()
            # Release cyclic runner callbacks and device arrays between scenes.
            del result
            gc.collect()
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
