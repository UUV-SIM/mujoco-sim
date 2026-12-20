"""Fail-closed parity checks for the actual simulator Standard/Pool default."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np

from uuv_mujoco.simulator import parser as simulator_parser, selection
from uuv_mujoco.station_setup import supports_assembly
from uuv_mujoco.subsea.mission_runtime import open_mission
from uuv_mujoco.subsea.optics import camera_intrinsics

# The protocol changes maps, disables the DVL and compares the default T200
# response. Stock-only Newton and the legacy force law cannot cover all cases.
PARITY_ENGINES = ("mujoco", "newton-mujoco")
POOL_GEOMS = ("pool_floor", "pool_wall_px", "pool_wall_nx", "pool_wall_py", "pool_wall_ny")
CAMERAS = ("stereo_left", "subsea_cam")


def _selection(engine, device, *flags):
    if engine not in PARITY_ENGINES or not supports_assembly(engine, device):
        raise ValueError(f"Unsupported engine/device combination {engine}/{device}")
    argv = ["--engine", engine, "--device", device, *flags]
    args = simulator_parser().parse_args(argv)
    setup = selection(args)
    return setup, args.profile


def actual_default(engine="newton-mujoco", device="cpu"):
    """Resolve the default loadout without overriding the selected backend calibration."""
    return _selection(engine, device)


def signature(setup, engine, device, profile, steps=40):
    """Capture compiled identity, every Pool boundary, cameras, sensors and motion."""
    config = setup.scene_config()
    with open_mission(config, engine=engine, device=device, physics_profile=profile) as plant:
        identity = plant.identity
        if identity.get("device") != device:
            raise AssertionError("Requested device was silently changed")
        if device == "cuda" and not str(identity.get("device_actual", "")).startswith("cuda"):
            raise AssertionError("CUDA request did not select a CUDA device")
        if plant.scene.profile != profile or identity.get("profile") != profile:
            raise AssertionError("Physical calibration profile changed")
        m, d = plant.model, plant.data
        names = [m.site(i).name for i in range(m.nsite)]
        if setup.dvl != ("dvl_site" in names):
            raise AssertionError("DVL request and mount presence disagree")
        if setup.sonar == "ping360" and "ping360_site" not in names:
            raise AssertionError("Requested Ping360 mount is missing")
        if setup.sonar == "echo" and "echo_site" not in names:
            raise AssertionError("Requested ECHO mount is missing")
        walls = {}
        for name in POOL_GEOMS:
            try:
                geom = m.geom(name)
            except KeyError as exc:
                raise AssertionError(f"Missing required Pool geometry {name}") from exc
            i = geom.id
            walls[name] = (m.geom_type[i], m.geom_pos[i].copy(), m.geom_quat[i].copy(),
                           m.geom_size[i].copy(), int(m.geom_contype[i]), int(m.geom_conaffinity[i]))
        cameras = {}
        if not set(CAMERAS) <= {m.camera(i).name for i in range(m.ncam)}:
            raise AssertionError("Standard camera mount missing")
        for name in (m.camera(index).name for index in range(m.ncam)):
            try:
                cam = m.camera(name)
            except KeyError as exc:
                raise AssertionError(f"Missing required camera {name}") from exc
            i = cam.id
            cameras[name] = dict(parent=int(m.cam_bodyid[i]), pos=m.cam_pos[i].copy(),
                                 quat=m.cam_quat[i].copy(), fovy=float(m.cam_fovy[i]),
                                 K=camera_intrinsics(m, name, 480, 270))
        base = m.body("base_link").id
        mass = float(m.body_mass[base])
        inertia = m.body_inertia[base].copy()
        tick0, time0 = int(plant.tick), float(d.time)
        start_q, start_v = d.qpos.copy(), d.qvel.copy()
        trace = []
        plant.enable()
        plant.demand[:] = [4., 4., -4., -4., .25, .25]
        for _ in range(steps):
            plant.step(20)
            trace.append((int(plant.tick), float(d.time), d.qpos.copy(), d.qvel.copy(),
                          d.ctrl.copy(), plant.demand.copy()))
        measurements = {k: dict(v) for k, v in plant.measurements.items()}
        required = {"imu", "bar30"}
        if setup.dvl:
            required.add("dvl")
        if setup.sonar == "ping360":
            required.add("ping360")
        if not setup.dvl and "dvl" in measurements:
            raise AssertionError("Disabled DVL is still delivering observations")
        if np.max(np.abs(d.qpos[:3] - start_q[:3])) <= 1.e-4 or np.max(np.abs(d.ctrl)) < .1:
            raise AssertionError("The fixed motor input did not excite the plant")
        missing = required - measurements.keys()
        if missing:
            raise AssertionError(f"Requested measured channels not delivered: {sorted(missing)}")
        for channel in required:
            packet = measurements[channel]
            for field in ("seq", "capture_s", "arrival_s", "delivered_s"):
                if field not in packet:
                    raise AssertionError(f"{channel} measurement missing {field}")
            if not (0 <= packet["capture_s"] <= packet["arrival_s"] <= packet["delivered_s"] <= d.time + 1e-9):
                raise AssertionError(f"{channel} delivery timestamps are noncausal")
        return dict(scene=plant.scene.digest, profile=identity["profile"], device=identity["device"],
                    device_actual=identity["device_actual"], dt=float(m.opt.timestep), spawn=m.body_pos[base].copy(),
                    mass=mass, inertia=inertia, walls=walls, cameras=cameras, tick0=tick0, time0=time0,
                    start_q=start_q, start_v=start_v, trace=trace, measurements=measurements)


def assert_parity(a, b, *, label, dvl_toggle=False):
    if not dvl_toggle and a["scene"] != b["scene"]:
        raise AssertionError(f"{label}: scene digest changed")
    for field in ("profile", "device", "device_actual", "dt", "spawn", "mass", "inertia", "tick0", "time0", "start_q", "start_v"):
        if isinstance(a[field], np.ndarray):
            np.testing.assert_array_equal(a[field], b[field], err_msg=f"{label}: {field} changed")
        elif a[field] != b[field]:
            raise AssertionError(f"{label}: {field} changed")
    if set(a["walls"]) != set(b["walls"]):
        raise AssertionError(f"{label}: Pool wall inventory changed")
    for name in a["walls"]:
        for x, y in zip(a["walls"][name], b["walls"][name], strict=True):
            if isinstance(x, np.ndarray):
                np.testing.assert_array_equal(x, y, err_msg=f"{label}: {name} changed")
            elif x != y:
                raise AssertionError(f"{label}: {name} changed")
    if set(a["cameras"]) != set(b["cameras"]):
        raise AssertionError(f"{label}: required camera inventory changed")
    for name in a["cameras"]:
        for key in ("parent", "fovy"):
            if a["cameras"][name][key] != b["cameras"][name][key]:
                raise AssertionError(f"{label}: {name} {key} changed")
        for key in ("pos", "quat", "K"):
            np.testing.assert_array_equal(a["cameras"][name][key], b["cameras"][name][key],
                                          err_msg=f"{label}: {name} {key} changed")
    if len(a["trace"]) != len(b["trace"]):
        raise AssertionError(f"{label}: simulation tick count changed")
    # Repeating a CUDA solve can change near-zero residuals in a parallel sum.
    # One double-precision epsilon in SI units applies to dynamics only.
    limit = np.finfo(np.float64).eps if a["device"] == "cuda" else 0.
    residual = np.zeros(4)
    for row_a, row_b in zip(a["trace"], b["trace"], strict=True):
        if row_a[:2] != row_b[:2]:
            raise AssertionError(f"{label}: time/tick changed")
        for i, (x, y) in enumerate(zip(row_a[2:], row_b[2:], strict=True)):
            residual[i] = max(residual[i], float(np.max(np.abs(x - y))))
            np.testing.assert_allclose(x, y, atol=limit if i < 2 else 0., rtol=0., equal_nan=False,
                                       err_msg=f"{label}: physical trajectory or force changed")
    for channel in ("imu", "bar30", "dvl", "ping360"):
        if channel == "dvl" and dvl_toggle:
            if channel not in a["measurements"] or channel in b["measurements"]:
                raise AssertionError("Unexpected DVL delivery during toggle")
            continue
        if (channel in a["measurements"]) != (channel in b["measurements"]):
            raise AssertionError(f"{label}: {channel} delivery changed")
        if channel in a["measurements"]:
            for key in ("seq", "capture_s", "arrival_s", "delivered_s"):
                if a["measurements"][channel][key] != b["measurements"][channel][key]:
                    raise AssertionError(f"{label}: {channel} {key} changed")
            for key in set(a["measurements"][channel]) & set(b["measurements"][channel]):
                if key not in ("seq", "capture_s", "arrival_s", "delivered_s"):
                    np.testing.assert_array_equal(a["measurements"][channel][key], b["measurements"][channel][key],
                                                  err_msg=f"{label}: {channel} measured data changed")
    return dict(zip(("qpos", "qvel", "ctrl", "demand"), residual.tolist(), strict=True))


def run(device="cpu", engine="newton-mujoco", profile=None):
    default_setup, resolved = actual_default(engine, device)
    if profile is not None and profile != resolved:
        raise ValueError(f"Actual default calibration is {resolved}, requested {profile}")
    explicit_setup, explicit_profile = _selection(
        engine, device, "--preset", "pool", "--vehicle", "standard", "--world", "pool", "--sonar", "ping360")
    if explicit_setup != default_setup or explicit_profile != resolved:
        raise AssertionError("Explicit loadout or calibration differs from actual simulator default")
    baseline = signature(default_setup, engine, device, resolved)
    explicit = signature(explicit_setup, engine, device, explicit_profile)
    same = assert_parity(baseline, explicit, label="explicit actual default")
    distinct, distinct_profile = _selection(
        engine, device, "--preset", "subsea", "--world", "wreck", "--vehicle", "standard", "--sonar", "off")
    if distinct_profile != resolved:
        raise AssertionError("Changing maps altered the Standard calibration")
    with open_mission(distinct.scene_config(), engine=engine, device=device, physics_profile=distinct_profile) as other:
        other.step(60)
        if other.scene.digest == baseline["scene"] or other.tick != 60:
            raise AssertionError("Distinct scene failed to advance")
    returned_setup, returned_profile = actual_default(engine, device)
    returned = signature(returned_setup, engine, device, returned_profile)
    back = assert_parity(baseline, returned, label="return to actual default")
    no_dvl_setup, no_dvl_profile = _selection(engine, device, "--no-dvl")
    if no_dvl_setup != replace(default_setup, dvl=False):
        raise AssertionError("DVL toggle changed the loadout")
    no_dvl = signature(no_dvl_setup, engine, device, no_dvl_profile)
    # Sensor toggles may change stream inventory only. Mounts are visual-only and
    # must leave calibration, inertia, walls, camera projection and dynamics exact.
    toggle = assert_parity(baseline, no_dvl, label="DVL off/on", dvl_toggle=True)
    return {"passed": True, "device": device, "engine": engine, "profile": resolved,
            "max_abs": dict(explicit=same, returned=back, dvl_toggle=toggle),
            "device_actual": baseline["device_actual"], "scene_sha256": baseline["scene"], "checks": ["actual-default", "explicit-selection",
            "return-after-distinct", "dvl-toggle", "pool-floor-and-four-walls", "sensor-only-physics",
            "stereo_left", "subsea_cam", "camera-extrinsics-intrinsics", "tick-time-force-trajectory",
            "imu-pressure-dvl-delivery"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--engine", choices=PARITY_ENGINES, default="newton-mujoco")
    parser.add_argument("--profile", default=None)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.engine, args.profile), sort_keys=True))


if __name__ == "__main__":
    main()
