"""Re-evaluate an archived Standard release with the installed production solvers.

This is an isolated open-water regression fixture, never a live vehicle mode.
Only the release and inputs enter integration. All reference states after release
are read for scoring. The 10 Hz PWM export lacks the 80 Hz measured voltage
series, so its held-release-voltage replay is a separate sensitivity check.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from tools.r147_scores import STARTS, errors, signals
from tools.vehicle_trial import load_plant, timing
from uuv_mujoco.physics.engines import warp_plant
from uuv_mujoco.physics.r147 import ARCHIVE_PROFILES, MANIFEST, REPLAY_PROFILES as PROFILES, TERMS
from uuv_mujoco.sim.physics.blue_collision import generate

DT = .0005
REFERENCE = dict(zip(ARCHIVE_PROFILES, ("hydro410/pairmix01", "balance410/short01", "balance410/buoyshort01"), strict=True))
PRODUCT = ("bluerov2_cad", "bluerov2_cfd")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(study, key):
    folder = study / "balance410/short01/cpu" / key
    path = folder / "native.npz"
    done = json.loads((folder / "done.json").read_text())
    if done["event"] != "complete" or sha(path) != done["trace"] or done["ticks"] != 60000:
        raise ValueError("Unverified release")
    with np.load(path, allow_pickle=False) as data:
        release, nominal = data["raw"][0], data["controls"]
    if (release.shape != (13,) or nominal.shape != (2400, 6) or not np.isfinite(release).all()
            or not np.isfinite(nominal).all() or np.max(np.abs(nominal)) >= 60.
            or not np.isclose(np.linalg.norm(release[3:7]), 1., rtol=0., atol=1.e-9)):
        raise ValueError("Invalid release or six-motor nominal input")
    return release, nominal, done["trace"]


def observations(raw):
    """Body surge/sway at COM, Bar30 depth and unwrapped ZYX angles."""
    rot = Rotation.from_quat(raw[:, [4, 5, 6, 3]])
    center = np.array([0., 0., .011])
    velocity = rot.inv().apply(raw[:, 7:10]) + np.cross(raw[:, 10:], center)
    depth = -raw[:, 2] - rot.apply([-.15, .04, .0925])[:, 2]
    angles = rot.as_euler("xyz")
    yaw = np.unwrap(angles[:, 2])
    if np.max(np.abs(np.diff(yaw))) >= np.pi/2:
        raise ValueError("Ambiguous yaw winding")
    return np.c_[velocity[:, :2], 100*(depth-depth[0]), np.degrees(angles[:, :2]), np.degrees(yaw-yaw[0])]


def pwm_series(study, key):
    source = study / "hydro410/mix01/pwm.csv"
    values = np.loadtxt(source, delimiter=",", skiprows=1, usecols=range(7))
    stamp = int(key[1:]) + np.arange(3000)/100.
    if (values.shape != (3834, 7) or not np.isfinite(values).all() or np.any(np.diff(values[:, 0]) <= 0.)
            or not np.array_equal(values[:, 1:], np.rint(values[:, 1:])) or np.any(abs(values[:, 1:] - 1500) > 400)):
        raise ValueError("Invalid archived RC-OUT export")
    # Never look ahead. The first release has no earlier command for its first 40 ms.
    index = np.searchsorted(values[:, 0], stamp, side="right") - 1
    pwm = np.full((len(stamp), 6), 1500, dtype=int)
    pwm[index >= 0] = values[index[index >= 0], 1:]
    packet = study / "balance410/closed01/cpu" / key / "input.json"
    voltage = float(json.loads(packet.read_text())["release"]["voltage"])
    if not 10. <= voltage <= 20.:
        raise ValueError("Invalid release voltage")
    return pwm, voltage, dict(export=sha(source), launch=sha(packet), neutral_ticks_100hz=int((index < 0).sum()))


def open_scene(folder):
    path = generate(Path(folder) / "model", shrouds=True).with_name("bluerov2_dfki_scene.xml")
    tree = ET.parse(path)
    floor = tree.find("worldbody/geom[@name='pool_floor']")
    if floor.get("pos") != "0 0 -8":
        raise ValueError("Unexpected DFKI reference floor")
    floor.set("pos", "0 0 -100")
    # This stock DFKI XML predates the 2 kHz maximum-step contract in the live pool.
    ET.SubElement(ET.SubElement(tree.getroot(), "custom"), "numeric",
                  name="max_physics_step_s", data=str(DT))
    tree.write(path)
    return path


def _load_deltas(terms, balance, resistance):
    """Compare current diagnostics against the original native column layout."""
    n = len(terms)
    if (terms.shape != (n, len(TERMS), 6) or balance.shape != (n, 33) or resistance.shape != (n, 12)
            or not all(np.isfinite(a).all() for a in (terms, balance, resistance))):
        raise ValueError("Invalid R147 load comparison")
    columns = dict(zip(TERMS, terms.transpose(1, 0, 2), strict=True))
    current = np.concatenate([columns[k] for k in ("active", "wet", "inertia", "world")], axis=1)
    # The archive stores six nominal, six active and three shaft entries first.
    return (current - balance[:, np.r_[6:12, 15:33]],
            columns["pressure"] + columns["circulation"] - resistance[:, 6:])


def replay(study, key, profile, device, mode, samples, folder):
    scene = open_scene(folder)
    initial, commands, proof = inputs(study, key)
    sources = dict(archive=proof, scene=sha(scene))
    direct = mode == "nominal"
    options = ["--headless", "--scene", str(scene), "--engine", "newton-mujoco", "--profile", profile,
               "--device", device, "--thruster-loop-hz", "80" if direct else "100", "--pwm-layout", "dfki"]
    voltage = None
    if not direct:
        commands, voltage, metadata = pwm_series(study, key)
        sources.update(metadata)
        options += ["--thruster-voltage", str(voltage)]
    _, state, _, setup, step, _ = load_plant(options)
    from sim.runtime.simulation_step_physics import apply_common_step_physics
    from sim.runtime.physics_step_guard import solver_contacts
    m, data = state.model, state.data
    runtime, physics = step.step_runtime, setup.physics
    driver = runtime.mujoco
    plant = warp_plant(driver, device)
    resident = driver.resident_loads
    gpu = plant.device.is_cuda
    solver = plant.solver
    site = physics.sitl_servo_runtime
    if ((profile in PROFILES and not resident) or m.opt.timestep != DT or m.nu != 6
            or state.initial_depth_hold.get("active") or data.time != 0. or not 1 <= samples <= 300):
        raise RuntimeError("Unexpected solver, release or clock")
    if direct and physics.thruster_actuator_runtime.thruster_global["reaction_torque_gain"] != 0.:
        raise ValueError("These archived force releases have no independent shaft moment")
    data.qpos[:7], data.qvel[:6] = initial[:7], initial[7:]
    mj.mj_forward(m, data)
    raw = np.empty((samples+1, 13))
    raw[0] = initial
    ticks = samples * 200
    durations = np.empty(ticks, dtype=np.int64)
    terms = np.empty((samples, len(TERMS), 6)) if profile in PROFILES else None
    applied = np.empty((len(commands), 6))
    crossing = None
    interval = 25 if direct else 20
    begin = time.monotonic()
    for i in range(ticks):
        if i % interval == 0:
            command = commands[i // interval]
            if direct:
                if resident:
                    driver.plant.motors.force.assign(np.asarray(command[None, :], np.float32))
                else:
                    data.ctrl[:] = command
            else:
                site.on_packet(command.tolist())
        start = time.perf_counter_ns()
        if direct:
            apply_common_step_physics(runtime, is_paused=False, thruster_due=False, thruster_dt=0.,
                                      auto_release_initial_hold=False)
        else:
            site.last_wall["value"] = time.monotonic()
            step.run_step(False, publish_ros=False)
        durations[i] = time.perf_counter_ns() - start
        if i % interval == 0:
            applied[i // interval] = data.ctrl
        if solver_contacts(driver, data):
            raise RuntimeError("Unintended contact in open-water replay")
        if crossing is None:
            x, y, z = data.xipos[1]
            if not (abs(x) < 9.5 and abs(y) < 11.5 and -7.5 < z < -.5):
                crossing = i + 1
        if terms is not None and i % 200 == 0:
            terms[i//200] = plant.hull.terms.numpy()[0]
        if (i+1) % 200 == 0:
            raw[(i+1)//200, :7], raw[(i+1)//200, 7:] = data.qpos[:7], data.qvel[:6]
    elapsed = time.monotonic() - begin
    if not np.isfinite(raw).all() or abs(data.time-ticks*DT) > 1.e-7:
        raise RuntimeError("Invalid simulated clock or trajectory")
    actual = applied[:ticks//interval]
    if direct:
        np.testing.assert_allclose(actual, commands[:len(actual)], rtol=1.e-7, atol=1.e-7)
    sig = observations(raw)
    table = study / "balance410/short01/series.csv"
    with table.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["key"] == key][1:samples+1]
    real = signals(rows, "real")
    result = dict(key=key, mode=mode, voltage=voltage, profile=profile, device=device, samples=samples,
                  engine="newton-mujoco", load_device=device if resident else "cpu",
                  actual=str(plant.device), cpu_solver=bool(solver.use_mujoco_cpu),
                  ticks=ticks, dt=DT, elapsed=elapsed, contacts=0, crossing_tick=crossing,
                  command_hz=1/(interval*DT), sources=sources, command_sha256=hashlib.sha256(commands.tobytes()).hexdigest(),
                  release_sha256=hashlib.sha256(initial.tobytes()).hexdigest(), timing=timing(durations[200:]) if samples > 1 else None)
    if np.any(np.isfinite(real[:, 0])):
        result["rmse"] = errors(real, sig[1:]).tolist()
    output = dict(raw=raw, signals=sig, applied=actual, cost_ns=durations)
    if terms is not None:
        result.update(model_sha256=MANIFEST, term_names=TERMS)
        output.update(terms=terms)
        if direct and profile in REFERENCE:
            folder = study / REFERENCE[profile] / ("gpu" if gpu else "cpu") / key
            done = json.loads((folder / "done.json").read_text())
            saved = folder / "native.npz"
            if sha(saved) != done["trace"]:
                raise ValueError("Unverified historical comparison")
            sources["comparison"] = done["trace"]
            with np.load(saved, allow_pickle=False) as recorded:
                target = recorded["raw"][np.r_[0, np.arange(2, samples+2)]].copy()
                target[:, 2] += done.get("column_offset_m", 0.)
                expected = recorded["balance"][:samples]
                resistance = recorded["resistance"][:samples]
                goal = recorded["controls"]
            np.testing.assert_allclose(goal, commands, atol=1.e-6, rtol=1.e-6)
            delta, pressure_delta = _load_deltas(terms, expected, resistance)
            result.update(first_load_error=float(abs(delta[0]).max()), load_peak=float(abs(delta).max()),
                          pressure_peak=float(abs(pressure_delta).max()),
                          state_peak=abs(raw - target).max(0).tolist(), archived_exit=done["crossing_tick"])
    return result, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--key", choices=STARTS, required=True)
    parser.add_argument("--profile", choices=PROFILES + PRODUCT, required=True)
    parser.add_argument("--mode", choices=("nominal", "pwm"), default="nominal")
    parser.add_argument("--samples", type=int, default=300)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="r147-water-") as folder:
        result, output = replay(args.study, args.key, args.profile, args.device, args.mode, args.samples, folder)
    np.savez_compressed(args.out / "trajectory.npz", **output)
    result["trajectory_sha256"] = sha(args.out / "trajectory.npz")
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
