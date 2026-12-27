"""Measure Heavy trim/recovery and validate station propulsion channel signs.

Examples::

    python -m tools.heavy_stability --engine newton-mujoco --seconds 0.5 --report report.json
    python -m tools.heavy_stability --engine newton-mujoco --device cuda --scenario release

Long duration scenarios are intentionally opt-in with ``--seconds``. This tool
uses the assembly runtime directly and does not start firmware or network peers.
Sample contacts are solver counts. Contact ticks count all solved steps
with at least one contact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from uuv_mujoco.assembly_runtime import advance_assembly, open_assembly
from uuv_mujoco.sim.runtime.physics_step_guard import solver_contacts
from uuv_mujoco.station_propulsion import mapping, spin_signs
from uuv_mujoco.station_setup import Setup
from uuv_mujoco.subsea.scene import SceneConfig


GATES = {
    "passive_60s": {"tilt_deg": 5., "depth_deviation_m": .20, "drift_m": .25},
    "recovery_30s": {"linear_speed_mps": .03, "angular_speed_rps": .05},
}


def _rotation_rpy(model, data, body_id):
    matrix = data.xmat[body_id].reshape(3, 3)
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, matrix.reshape(-1))
    euler = np.empty(3)
    mujoco.mju_quat2Vel(euler, quat, 1.)
    # Stable ZYX Euler extraction from the actual compiled body transform.
    roll = np.arctan2(matrix[2, 1], matrix[2, 2])
    pitch = np.arcsin(np.clip(-matrix[2, 0], -1., 1.))
    yaw = np.arctan2(matrix[1, 0], matrix[0, 0])
    return np.array((roll, pitch, yaw))


def mapping_report():
    heavy = Setup(vehicle="heavy", tool="none")
    scout = Setup(vehicle="scout", tool="none")
    hchannels = mapping(heavy)[2]
    schannels = mapping(scout)[2]
    return {
        "heavy_channels": list(hchannels),
        "heavy_pwm7_pwm8": list(hchannels[6:8]),
        "heavy_spin_signs": list(spin_signs(heavy)),
        "scout_channels": list(schannels),
        "scout_pwm_signs": list(mapping(scout)[3]),
        "scout_spin_signs": list(spin_signs(scout)),
    }



def _resident_loads(plant, channel):
    """Read the last solved thruster loads from the Warp plant."""
    motors = plant.motors
    index = motors.names.index(channel)  # Device rows follow actuator order.
    force = motors.force.numpy()[0].astype(float)
    # Warp keeps thrust after inflow and clamping; the report's thrust precedes both.
    if motors.params.inflow.enabled or not motors.low.numpy()[index] < force[index] < motors.high.numpy()[index]:
        raise RuntimeError(f"Cannot recover immersed static thrust for {channel}: inflow or clamp applied")
    # Reaction torque is stored in world axes, at the pose entering the last step.
    pose = plant.states[1 - plant.current].body_q.numpy()[plant.ids[0]]
    reaction = Rotation.from_quat(pose[3:]).inv().apply(motors.reaction_world.numpy()[0])
    return (float(force[index]), force @ motors.axes.numpy(), force @ motors.moments.numpy(), reaction)


def _channel_pulse(vehicle, channel, sign, *, engine, device, command, seconds):
    config = SceneConfig(world="pool", vehicle=vehicle, tool="none", fixture="survey",
                         sonar=False, dvl=False, cad=False, hardware=False, trim=True,
                         live_instruments=True, dt=.0005)
    with open_assembly(config, engine=engine, device=device, profile="current") as env:
        runtime = env["step_setup"].step_runtime
        runtime.initial_depth_hold["active"] = False
        motor = env["physics_setup"].physics.thruster_actuator_runtime
        model, data = runtime.model, runtime.data
        base = model.body("base_link").id
        steps = max(1, int(round(seconds / model.opt.timestep)))
        motor.target.update({name: 0. for name in motor.all_thruster_names})
        motor.target[channel] = float(sign * command)
        start = data.xpos[base].copy()
        for _ in range(steps):
            advance_assembly(runtime, lambda: None)
        displacement = data.xpos[base] - start
        if getattr(runtime.mujoco, "resident_loads", False):
            force, body_force, site_torque, reaction_torque = _resident_loads(runtime.mujoco.plant, channel)
        else:
            force = (float(motor.last_static_force_n.get(channel, 0.))
                     * float(motor.last_immersion_scale.get(channel, 0.)))
            body_force = motor.last_force_body
            site_torque = motor.last_torque_body
            reaction_torque = motor.last_reaction_torque_body
        return {
            "force_n": force,
            "body_force_n": body_force.copy().tolist(),
            "body_site_torque_nm": site_torque.copy().tolist(),
            "body_reaction_torque_nm": reaction_torque.copy().tolist(),
            "ctrl_n": float(data.ctrl[motor.actuator_ids[channel]]),
            "world_displacement_m": displacement.tolist(),
            "finite": bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()),
            "contact_ticks": runtime.contact_counts["contact_steps"],
            "reaction_gain": float(motor.thruster_global.get("reaction_torque_gain", 0.)),
        }


def channel_audit(vehicle, *, engine="newton-mujoco", device="cpu", command=.8, seconds=.05):
    """Pulse each channel from fresh identical states and inspect force/moment."""
    channels = mapping(Setup(vehicle=vehicle, tool="none"))[2]
    entries = []
    for channel in channels:
        negative = _channel_pulse(vehicle, channel, -1, engine=engine, device=device,
                                  command=command, seconds=seconds)
        positive = _channel_pulse(vehicle, channel, 1, engine=engine, device=device,
                                  command=command, seconds=seconds)
        config = SceneConfig(world="pool", vehicle=vehicle, tool="none", sonar=False, dvl=False,
                             cad=False, hardware=False, live_instruments=True, dt=.0005)
        # Use the compiled assembly geometry as the site moment reference.
        from uuv_mujoco.subsea.scene import build
        model = build(config, profile="current").model
        aid = model.actuator(channel).id
        site = model.actuator_trnid[aid, 0]
        base = model.body("base_link").id
        expected = np.cross(model.site_pos[site] - model.body_ipos[base], model.actuator_gear[aid, :3])
        spin = spin_signs(Setup(vehicle=vehicle, tool="none"))[channels.index(channel)]
        entry = {"name": channel, "positive_force_n": positive["force_n"],
                 "negative_force_n": negative["force_n"],
                 "positive_body_force_n": positive["body_force_n"],
                 "negative_body_force_n": negative["body_force_n"],
                 "positive_site_torque_nm": positive["body_site_torque_nm"],
                 "expected_torque_per_n": expected.tolist(),
                 "positive_reaction_nm": positive["body_reaction_torque_nm"],
                 "negative_reaction_nm": negative["body_reaction_torque_nm"],
                 "reaction_gain": positive["reaction_gain"], "reaction_sign_expected": int(spin),
                 "positive_motion_body_m": positive["world_displacement_m"],
                 "negative_motion_body_m": negative["world_displacement_m"],
                 "site_moment_norm_nm": float(np.linalg.norm(expected)),
                 "sign_ok": bool(positive["force_n"] > 0 and negative["force_n"] < 0),
                 "finite": positive["finite"] and negative["finite"],
                 "contact_ticks": positive["contact_ticks"] + negative["contact_ticks"]}
        entries.append(entry)
    return {"vehicle": vehicle, "engine": engine, "device": device,
            "duration_per_pulse_s": seconds, "command_fraction": command,
            "channels": entries, "channel_count": len(entries),
            "pass": bool(len(entries) == len(channels) and all(e["sign_ok"] and e["finite"] for e in entries))}


def _scenario(tool, scenario, axis, sign, seconds, engine, device, current):
    config = SceneConfig(world="pool", vehicle="heavy", tool=tool, fixture="survey",
                         sonar=False, dvl=False, cad=False, hardware=False, current=tuple(current),
                         live_instruments=True, dt=.0005, trim=True)
    profile = "current"
    with open_assembly(config, engine=engine, device=device, profile=profile) as env:
        runtime = env["step_setup"].step_runtime
        model, data = runtime.model, runtime.data
        base = model.body("base_link").id
        runtime.initial_depth_hold["active"] = False
        mujoco.mj_forward(model, data)
        start_pos = data.xpos[base].copy()
        trim_euler = _rotation_rpy(model, data, base)
        if scenario == "perturb":
            data.qvel[axis] = sign * (.20 if axis < 3 else .30)
        elif scenario == "tilt":
            q = np.zeros(4)
            mujoco.mju_euler2Quat(q, np.array((sign * np.deg2rad(10.) if axis == 3 else 0.,
                                                   sign * np.deg2rad(10.) if axis == 4 else 0., 0.)), "XYZ")
            data.qpos[3:7] = q
        elif scenario != "release":
            raise ValueError(f"Unknown scenario {scenario}")
        mujoco.mj_forward(model, data)
        initial_euler = _rotation_rpy(model, data, base)
        steps = int(round(seconds / .0005))
        peaks = np.zeros(6)
        peak_tilt = 0.
        samples = []
        settle_time = None
        band_started = None
        settled_at = None
        end_speed = None
        for tick in range(steps):
            sample = tick % 200 == 0 or tick == steps - 1
            advance_assembly(runtime, lambda: None)
            pose = data.xpos[base].copy()
            vel = data.qvel[:6].copy()
            euler = _rotation_rpy(model, data, base)
            peaks[:3] = np.maximum(peaks[:3], np.abs(pose - start_pos))
            peaks[3:] = np.maximum(peaks[3:], np.abs(euler - trim_euler))
            peak_tilt = max(peak_tilt, float(np.rad2deg(np.max(np.abs(euler[:2])))))
            if sample:
                count = solver_contacts(runtime.mujoco, data)
                samples.append({"time_s": float(data.time), "position_m": pose.tolist(),
                                "rpy_deg": np.rad2deg(euler).tolist(), "velocity": vel.tolist(),
                                "contacts": count,
                                "thruster_target": dict(runtime.thr_target),
                                "thruster_names": list(runtime.thr_target)})
            limit = np.r_[np.full(3, .03), np.full(3, .05)]
            in_band = np.all(np.abs(vel) < limit)
            if in_band:
                if band_started is None:
                    band_started = float(data.time)
                if data.time - band_started >= 2.0 and settled_at is None:
                    settled_at = band_started
            else:
                band_started = None
            end_speed = vel
        final_rpy = np.rad2deg(_rotation_rpy(model, data, base))
        end_position = data.xpos[base].copy()
        finite = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
        in_recovery_band = bool(np.all(np.abs(end_speed[:3]) < .03)
                                and np.all(np.abs(end_speed[3:]) < .05))
        passive_applicable = scenario == "release" and np.linalg.norm(current) == 0.
        contacts = runtime.contact_counts["contact_steps"]
        checks = {"finite": finite, "no_contact": contacts == 0,
                  "passive_tilt": (peak_tilt < GATES["passive_60s"]["tilt_deg"] if passive_applicable else None),
                  "passive_depth": (abs(float(end_position[2] - start_pos[2])) < GATES["passive_60s"]["depth_deviation_m"] if passive_applicable else None),
                  "passive_drift": (float(np.linalg.norm(end_position[:2] - start_pos[:2])) < GATES["passive_60s"]["drift_m"] if passive_applicable else None),
                  "sustained_recovery": (settled_at is not None if scenario in ("perturb", "tilt") else None)}
        assessed = [value for value in checks.values() if value is not None]
        passed = bool(all(assessed)) if seconds >= (60. if passive_applicable else 30. if scenario in ("perturb", "tilt") else 0.) else None
        return {
            "tool": tool, "scenario": scenario, "axis": int(axis), "sign": int(sign),
            "duration_s": float(seconds), "engine": engine, "device": device,
            "current_world_mps": list(current), "start_position_m": start_pos.tolist(),
            "trim_rpy_deg": np.rad2deg(trim_euler).tolist(),
            "initial_rpy_deg": np.rad2deg(initial_euler).tolist(),
            "end_position_m": end_position.tolist(), "position_excursion_m": peaks[:3].tolist(),
            "end_rpy_deg": final_rpy.tolist(), "peak_tilt_deg": peak_tilt,
            "end_velocity": end_speed.tolist(), "end_velocity_in_band": in_recovery_band,
            "settled_at_s": settled_at, "contact_ticks": contacts,
            "checks": checks, "pass": passed,
            "diagnosis": "pass" if passed else "measured; gate duration not reached" if passed is None else "gate failed",
            "samples": samples,
        }


def run(args):
    tools = ("none", "gripper", "arm") if args.tool == "all" else (args.tool,)
    results = []
    for tool in tools:
        results.append(_scenario(tool, args.scenario, args.axis, args.sign, args.seconds,
                                 args.engine, args.device, args.current))
    return {"version": 1, "gates": GATES, "mapping": mapping_report(), "results": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("newton-mujoco",), default="newton-mujoco")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--tool", choices=("all", "none", "gripper", "arm"), default="all")
    parser.add_argument("--scenario", choices=("release", "perturb", "tilt"), default="release")
    parser.add_argument("--axis", type=int, choices=range(6), default=0)
    parser.add_argument("--sign", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--seconds", type=float, default=.5)
    parser.add_argument("--current", nargs=3, type=float, default=(0., 0., 0.))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if args.seconds <= 0 or args.seconds > 3600:
        parser.error("--seconds must be in (0, 3600]")
    payload = run(args)
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
