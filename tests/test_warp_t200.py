"""Warp T200 tests compare device motors against the production CPU actuator."""
from copy import copy
import csv
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import warp as wp

from physics.warp_t200 import WarpT200
from physics.t200 import _current_pwm
from sim.physics.thruster_force_performance import native_pwm_direction, rotor_rpm_from_command
from sim.physics.thruster_voltage import select_supply_voltage


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_motor_response_matches_production_across_voltages_and_reversal(simulator, device):
    wp.init()
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    sim = simulator("--engine", "newton-mujoco", "--profile", "bluerov2_cfd")
    actuator = sim.thruster_actuator
    data, model = sim.data, sim.model
    base = model.body("base_link").id
    data.qpos[2] = -1.
    mujoco.mj_forward(model, data)
    xyz = data.xpos[base]
    q = data.xquat[base]
    pose = np.r_[xyz, q[1:], q[0]].astype(np.float32).reshape(1, 7)
    state = SimpleNamespace(body_q=wp.array(pose, dtype=wp.transform, device=device),
                            body_qd=wp.zeros(1, dtype=wp.spatial_vector, device=device))
    ctrl = wp.zeros(model.nu, dtype=wp.float32, device=device)
    control = SimpleNamespace(mujoco=SimpleNamespace(ctrl=ctrl))
    motors = WarpT200(actuator, np.array([0], np.int32), device)
    targets = wp.zeros((1, model.nu), dtype=wp.float32, device=device)
    dt = wp.array(np.array([.0125], np.float32), dtype=wp.float32, device=device)
    currents = wp.zeros(1, dtype=wp.vec3, device=device)
    order = sorted(actuator.actuator_ids, key=actuator.actuator_ids.get)
    for voltage in (10., 14.8, 20.):
        select_supply_voltage(actuator.perf_cfg, voltage)
        motors.voltage.assign(np.array([voltage], np.float32))
        for value in (0., .0625, .2, .8, 1., -.3, -1., 0.):
            for name in order:
                actuator.target[name] = value
            targets.assign(np.full((1, model.nu), value, np.float32))
            actuator.update_forces(.0125, base_id=base)
            motors.launch(state, control, targets, dt, currents)
            wp.synchronize_device(device)
            rpm = np.array([actuator.rotor_rpm[n] for n in order])
            drive = np.array([actuator.state[n] for n in order])
            force = data.ctrl.copy()
            native = [native_pwm_direction(n, actuator.perf_cfg) * actuator.state[n] for n in order]
            amps = np.interp([_current_pwm(v) for v in native], actuator.perf_cfg["pwm"], actuator.perf_cfg["current_a"])
            np.testing.assert_allclose(motors.rpm.numpy()[0], rpm, rtol=1e-4, atol=.05)
            np.testing.assert_allclose(motors.drive.numpy()[0], drive, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(motors.force.numpy()[0], force, rtol=1e-4, atol=.002)
            np.testing.assert_allclose(ctrl.numpy(), force, rtol=1e-4, atol=.002)
            np.testing.assert_allclose(motors.amps.numpy()[0], amps, rtol=1e-4, atol=.002)
            np.testing.assert_allclose(motors.power.numpy()[0], amps*voltage, rtol=1e-4, atol=.04)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_immersion_inflow_reaction_and_cached_step(simulator, device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    sim = simulator("--engine", "newton-mujoco", "--profile", "bluerov2_cfd")
    actuator, model, data = sim.thruster_actuator, sim.model, sim.data
    base = model.body("base_link").id
    actuator.thruster_global["inflow_enabled"] = True
    actuator.thruster_global["reaction_torque_gain"] = .012
    actuator.yaw_torque_scale = .8
    flow = np.array([.15, -.1, .06])
    actuator.current_velocity_sampler = lambda position, t: flow
    data.qvel[:3] = [.25, -.12, .09]
    data.qvel[3:6] = [.2, -.3, .4]
    data.qpos[3:7] = [np.cos(.13), np.sin(.13), 0., 0.]
    mujoco.mj_forward(model, data)
    q = data.xquat[base]
    rotation = data.xmat[base].reshape(3, 3)
    angular_world = rotation @ data.qvel[3:6]
    com_velocity = data.qvel[:3] + np.cross(angular_world, rotation @ model.body_ipos[base])
    state = SimpleNamespace(body_q=wp.array(np.r_[data.xpos[base], q[1:], q[0]].astype(np.float32).reshape(1, 7), dtype=wp.transform, device=device),
                            body_qd=wp.array(np.r_[com_velocity, angular_world].astype(np.float32).reshape(1, 6), dtype=wp.spatial_vector, device=device))
    control = SimpleNamespace(mujoco=SimpleNamespace(ctrl=wp.zeros(model.nu, dtype=wp.float32, device=device)))
    targets = wp.zeros((1, model.nu), dtype=wp.float32, device=device)
    motor_dt = wp.array(np.array([.01], np.float32), dtype=wp.float32, device=device)
    currents = wp.array(flow.astype(np.float32).reshape(1, 3), dtype=wp.vec3, device=device)
    motors = WarpT200(actuator, np.array([0], np.int32), device)
    order = sorted(actuator.actuator_ids, key=actuator.actuator_ids.get)
    commands = np.array([.8, -.8, .5, -.5, .7, -.7], dtype=np.float32)
    targets.assign(commands.reshape(1, -1))
    for name, command in zip(order, commands):
        actuator.target[name] = float(command)
    for height in (-.3, -.01, .03, .3):
        data.qpos[2] = height
        mujoco.mj_forward(model, data)
        q = data.xquat[base]
        state.body_q.assign(np.r_[data.xpos[base], q[1:], q[0]].astype(np.float32).reshape(1, 7))
        actuator.update_forces(.01, base_id=base)
        motors.launch(state, control, targets, motor_dt, currents)
        wp.synchronize_device(device)
        np.testing.assert_allclose(motors.force.numpy()[0], data.ctrl, rtol=1e-4, atol=.002)
        np.testing.assert_allclose(motors.reaction_world.numpy()[0], actuator.last_reaction_torque_world,
                                   rtol=1e-4, atol=.0001)
        snapshot = copy(actuator)
        motors._read_diagnostics(snapshot)
        for name in order:
            assert snapshot.last_static_force_n[name] == pytest.approx(actuator.last_static_force_n[name], abs=.002)
            assert snapshot.last_immersion_scale[name] == pytest.approx(actuator.last_immersion_scale[name], abs=1e-6)
        np.testing.assert_allclose(snapshot.last_force_body, actuator.last_force_body, atol=.002)
        np.testing.assert_allclose(snapshot.last_torque_body, actuator.last_torque_body, atol=.0005)
        np.testing.assert_allclose(snapshot.last_reaction_torque_body, actuator.last_reaction_torque_body, atol=.0001)
    old_sample = motors.sample.numpy().copy()
    old_rpm = motors.rpm.numpy().copy()
    old_force = motors.force.numpy().copy()
    motor_dt.assign(np.array([-1.], np.float32))
    targets.assign(np.zeros((1, model.nu), np.float32))
    control.mujoco.ctrl.zero_()
    motors.launch(state, control, targets, motor_dt, currents)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(motors.rpm.numpy(), old_rpm)
    np.testing.assert_array_equal(motors.force.numpy(), old_force)
    np.testing.assert_array_equal(motors.sample.numpy(), old_sample)
    np.testing.assert_array_equal(control.mujoco.ctrl.numpy(), old_force[0])
    motor_dt.assign(np.array([0.], np.float32))
    motors.launch(state, control, targets, motor_dt, currents)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(motors.rpm.numpy(), old_rpm)


def test_calibration_scales_controls_and_reaction_in_both_frames(simulator):
    from tools.gpu_calibration import _launch_scaled_motors

    actuator = simulator("--engine", "newton-mujoco", "--profile", "bluerov2_cfd").thruster_actuator
    actuator.thruster_global["reaction_torque_gain"] = .125
    motors = WarpT200(actuator, np.array([0], np.int32), "cpu")
    # A half turn about X reverses the vertical motor's world torque.
    pose = np.array([[0., 0., -1., 1., 0., 0., 0.]], np.float32)
    state = SimpleNamespace(body_q=wp.array(pose, dtype=wp.transform, device="cpu"))
    force = np.zeros((1, motors.nu), np.float32)
    i = motors.names.index("ver_rf")
    force[0, i] = -2.
    motors.force.assign(force)
    ratio = wp.full(force.shape, 1.5, dtype=float, device="cpu")
    adjusted = wp.zeros_like(motors.force)
    ctrl = wp.zeros(motors.nu, dtype=float, device="cpu")
    _launch_scaled_motors(motors, state, ctrl, ratio, adjusted, wp.zeros_like(motors.invalid))

    np.testing.assert_array_equal(motors.force.numpy(), force)
    np.testing.assert_array_equal(ctrl.numpy(), force[0] * 1.5)
    expected = motors.axes.numpy()[i] * motors.spin.numpy()[i] * .375
    np.testing.assert_allclose(motors.reaction_body.numpy()[0], expected)
    np.testing.assert_allclose(motors.reaction_world.numpy()[0], -expected)


def test_dynamic_surface_rejected(simulator):
    sim = simulator("--engine", "newton-mujoco")
    sim.thruster_actuator.surface_height_sampler = lambda position, time: 0.
    with pytest.raises(ValueError, match="dynamic surface"):
        WarpT200(sim.thruster_actuator, np.array([0], np.int32), "cpu")


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_multiple_worlds_and_invalid_voltage(simulator, device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    sim = simulator("--engine", "newton-mujoco", "--profile", "bluerov2_cfd")
    actuator, model = sim.thruster_actuator, sim.model
    poses = np.array([[0., 0., -1., 0., 0., 0., 1.], [0., 0., -1., 0., 0., 0., 1.]], np.float32)
    state = SimpleNamespace(body_q=wp.array(poses, dtype=wp.transform, device=device),
                            body_qd=wp.zeros(2, dtype=wp.spatial_vector, device=device))
    ctrl = wp.zeros(2*model.nu, dtype=wp.float32, device=device)
    control = SimpleNamespace(mujoco=SimpleNamespace(ctrl=ctrl))
    motors = WarpT200(actuator, np.array([0, 1], np.int32), device)
    targets = wp.array(np.array([[.7]*model.nu, [-.7]*model.nu], np.float32), dtype=wp.float32, device=device)
    dt = wp.array(np.array([.01, .01], np.float32), dtype=wp.float32, device=device)
    current = wp.zeros(2, dtype=wp.vec3, device=device)
    motors.launch(state, control, targets, dt, current)
    wp.synchronize_device(device)
    result = motors.force.numpy()
    assert np.all(result[0] > 0.) and np.all(result[1] < 0.)
    np.testing.assert_array_equal(ctrl.numpy(), result.reshape(-1))
    motors.voltage.assign(np.array([14., 30.], np.float32))
    motors.launch(state, control, targets, dt, current)
    wp.synchronize_device(device)
    assert np.all(np.isnan(ctrl.numpy()[model.nu:]))
    assert np.all(motors.invalid.numpy()[1] == 1)
    assert np.all(motors.invalid.numpy()[0] == 0)


def test_cuda_graph_replays_motor_state_with_updated_command(simulator):
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    device = "cuda:0"
    sim = simulator("--engine", "newton-mujoco", "--profile", "bluerov2_cfd")
    actuator, count = sim.thruster_actuator, sim.model.nu
    state = SimpleNamespace(body_q=wp.array(np.array([[0., 0., -1., 0., 0., 0., 1.]], np.float32), dtype=wp.transform, device=device),
                            body_qd=wp.zeros(1, dtype=wp.spatial_vector, device=device))
    targets = wp.array(np.full((1, count), .7, np.float32), dtype=wp.float32, device=device)
    dt = wp.array(np.array([.01], np.float32), dtype=wp.float32, device=device)
    currents = wp.zeros(1, dtype=wp.vec3, device=device)
    captured = WarpT200(actuator, np.array([0], np.int32), device)
    regular = WarpT200(actuator, np.array([0], np.int32), device)
    first = SimpleNamespace(mujoco=SimpleNamespace(ctrl=wp.zeros(count, dtype=wp.float32, device=device)))
    second = SimpleNamespace(mujoco=SimpleNamespace(ctrl=wp.zeros(count, dtype=wp.float32, device=device)))
    captured.launch(state, first, targets, dt, currents)
    regular.launch(state, second, targets, dt, currents)
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device) as capture:
        captured.launch(state, first, targets, dt, currents)
    for command in (.3, -.8, -.8, 0.):
        targets.assign(np.full((1, count), command, np.float32))
        wp.capture_launch(capture.graph)
        regular.launch(state, second, targets, dt, currents)
    wp.synchronize_device(device)
    np.testing.assert_allclose(captured.rpm.numpy(), regular.rpm.numpy(), atol=1.e-5)
    np.testing.assert_allclose(first.mujoco.ctrl.numpy(), second.mujoco.ctrl.numpy(), atol=1.e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("inflow", [False, True])
def test_batched_voltage_immersion_reversal_sweep(simulator, device, inflow):
    from itertools import product
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    sim = simulator("--engine", "newton-mujoco", "--profile", "bluerov2_cfd")
    actuator, model, data = sim.thruster_actuator, sim.model, sim.data
    actuator.thruster_global["inflow_enabled"] = inflow
    flow = np.array([.3, -.15, .1])
    actuator.current_velocity_sampler = lambda position, time: flow
    base = model.body("base_link").id
    order = sorted(actuator.actuator_ids, key=actuator.actuator_ids.get)
    commands = (-1., -.5, -.0625, -.05, 0., .05, .0625, .25, .5, .75, 1.)
    cases = list(product((10., 12., 14.8, 18., 20.), (-.08, 0., .08), (0., .005, .025), commands))
    expected_force, expected_rpm, expected_amps = [], [], []
    poses = np.zeros((len(cases), 7), np.float32)
    poses[:, 6] = 1.
    target = np.empty((len(cases), model.nu), np.float32)
    dt = np.empty(len(cases), np.float32)
    voltage = np.empty(len(cases), np.float32)
    for i, (v, height, delta, command) in enumerate(cases):
        select_supply_voltage(actuator.perf_cfg, v)
        data.qpos[2] = height
        mujoco.mj_forward(model, data)
        for name in order:
            actuator.rotor_rpm[name] = 500.
            actuator.target[name] = command
        actuator.update_forces(delta, base_id=base)
        expected_force.append(data.ctrl.copy())
        expected_rpm.append([actuator.rotor_rpm[n] for n in order])
        native = [actuator.state[n] * native_pwm_direction(n, actuator.perf_cfg) for n in order]
        expected_amps.append(np.interp([_current_pwm(x) for x in native], actuator.perf_cfg["pwm"], actuator.perf_cfg["current_a"]))
        poses[i, 2] = height
        target[i] = command
        dt[i], voltage[i] = delta, v
    state = SimpleNamespace(body_q=wp.array(poses, dtype=wp.transform, device=device),
                            body_qd=wp.zeros(len(cases), dtype=wp.spatial_vector, device=device))
    ctrl = wp.zeros(len(cases)*model.nu, dtype=wp.float32, device=device)
    motors = WarpT200(actuator, np.arange(len(cases), dtype=np.int32), device)
    motors.rpm.assign(np.full((len(cases), model.nu), 500., np.float32))
    motors.voltage.assign(voltage)
    motors.launch(state, SimpleNamespace(mujoco=SimpleNamespace(ctrl=ctrl)),
                  wp.array(target, dtype=wp.float32, device=device), wp.array(dt, dtype=wp.float32, device=device),
                  wp.array(np.tile(flow, (len(cases), 1)).astype(np.float32), dtype=wp.vec3, device=device))
    wp.synchronize_device(device)
    np.testing.assert_allclose(motors.rpm.numpy(), expected_rpm, rtol=1e-4, atol=.05)
    np.testing.assert_allclose(motors.force.numpy(), expected_force, rtol=1e-4, atol=.002)
    np.testing.assert_allclose(motors.amps.numpy(), expected_amps, rtol=1e-4, atol=.002)


def test_propulsion_controls_do_not_overwrite_interleaved_payload(simulator):
    sim = simulator('--engine', 'newton-mujoco', '--profile', 'bluerov2_cfd')
    actuator = sim.thruster_actuator
    # Simulate a joint actuator inserted between six site actuators.
    actuator.model = SimpleNamespace(nu=7, site_pos=actuator.model.site_pos,
                                     body_ipos=actuator.model.body_ipos)
    actuator.actuator_ids = {name: i + (i >= 3) for name, i in actuator.actuator_ids.items()}
    actuator.actuator_ids["arm_motor"] = 3
    actuator.ctrlrange = np.insert(actuator.ctrlrange, 3, [-8., 8.], axis=0)
    motors = WarpT200(actuator, np.array([0], np.int32), 'cpu')
    assert motors.nu == 6
    state = SimpleNamespace(body_q=wp.array(np.array([[0, 0, -1, 0, 0, 0, 1]], np.float32), dtype=wp.transform, device='cpu'), body_qd=wp.zeros(1, dtype=wp.spatial_vector, device='cpu'))
    ctrl = wp.full(7, 123., dtype=wp.float32, device='cpu')
    motors.launch(state, SimpleNamespace(mujoco=SimpleNamespace(ctrl=ctrl)), wp.zeros((1, 6), dtype=float, device='cpu'), wp.zeros(1, dtype=float, device='cpu'), wp.zeros(1, dtype=wp.vec3, device='cpu'))
    assert ctrl.numpy()[3] == 123.


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("history", [False, True])
def test_replay_release_seeds_resident_motors(simulator, monkeypatch, device, history):
    if device == "cuda" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setenv("UUV_RUN_MODE", "plant_replay")
    monkeypatch.setenv("ROS2_UUV_ALLOW_RCOUT_PLANT_OVERRIDE", "1")
    monkeypatch.setenv("UUV_REAL_START_SEED_THRUSTER_STATE", "1")
    monkeypatch.delenv("UUV_REAL_START_THRUSTER_STATE_SEED_JSON", raising=False)
    if history:
        monkeypatch.setenv("UUV_REAL_START_THRUSTER_STATE_SEED_JSON", '{"ver_rf": -0.45, "yaw_lr": 0.3}')
    sim = simulator("--profile", "bluerov2_cfd", "--initial-depth-m", "1.5",
                    "--hold-initial-depth-until-release", "--device", device,
                    *(["--cuda-graph"] if device == "cuda" else []))
    step = sim.steps.step_runtime.mujoco
    assert step.resident_loads
    a = sim.thruster_actuator
    motors = step.plant.motors
    data = sim.data
    # Capture both alternating graphs with a different prior motor state.
    for _ in range(4):
        step.prepare(data, True, .01)
        step.mj_step(sim.model, data)
        sim.state.apply_initial_depth_hold()
    assert len(step.plant.graphs) == 2
    a.target.update(ver_rf=.6, ver_lf=.6)
    if history:
        a.perf_cfg["voltage_trace"] = {"time": np.array([0., 1.]), "voltage": np.array([13., 13.])}
    assert sim.state.initial_depth_runtime.release("replay")
    seeded = data.ctrl.copy()
    rpm = [a.rotor_rpm[n] for n in motors.names]
    drive = [a.state[n] for n in motors.names]
    vertical = seeded[a.actuator_ids["ver_rf"]]
    if history:
        assert vertical < 0
    else:
        assert vertical == pytest.approx(21.814, abs=.001)
    voltage = a.perf_cfg["selected_voltage"]
    pulses = [_current_pwm(native_pwm_direction(n, a.perf_cfg) * a.state[n]) for n in motors.names]
    amps = np.interp(pulses, a.perf_cfg["pwm"], a.perf_cfg["current_a"])
    np.testing.assert_allclose(motors.amps.numpy()[0], amps, rtol=1e-6)
    np.testing.assert_allclose(motors.power.numpy()[0], amps * voltage, rtol=1e-6)
    step.prepare(data, False, 0.)
    step.mj_step(sim.model, data)
    np.testing.assert_allclose(data.ctrl, seeded, rtol=1e-6)
    np.testing.assert_allclose(motors.rpm.numpy()[0], rpm, rtol=1e-6)
    np.testing.assert_allclose(motors.drive.numpy()[0], drive, rtol=1e-6)
    assert motors.voltage.numpy()[0] == pytest.approx(a.perf_cfg["selected_voltage"])
    # Advance a separate host history at the same pose and motor deadline.
    ref = copy(a)
    ref.data = copy(data)
    ref.state = a.state.copy()
    ref.rotor_rpm = a.rotor_rpm.copy()
    ref.force_cmd = a.force_cmd.copy()
    ref.perf_cfg = a.perf_cfg.copy()
    ref.update_forces(.01, base_id=sim.state.base_id)
    expected_rpm = [ref.rotor_rpm[n] for n in motors.names]
    step.prepare(data, True, .01)
    step.mj_step(sim.model, data)
    np.testing.assert_allclose(data.ctrl, ref.data.ctrl, rtol=1e-4, atol=.002)
    np.testing.assert_allclose(motors.rpm.numpy()[0], expected_rpm, rtol=1e-4, atol=.05)


@pytest.mark.parametrize("seed", [False, True])
def test_pending_release_on_motor_deadline(simulator, monkeypatch, seed):
    from sim.runtime.simulation_step_physics import apply_common_step_physics

    monkeypatch.setenv("UUV_RUN_MODE", "plant_replay")
    monkeypatch.setenv("ROS2_UUV_ALLOW_RCOUT_PLANT_OVERRIDE", "1")
    monkeypatch.setenv("UUV_REAL_START_SEED_THRUSTER_STATE", "1" if seed else "0")
    monkeypatch.setenv("UUV_REAL_START_THRUSTER_STATE_SEED_JSON", '{"ver_rf": -0.45}')
    sim = simulator("--profile", "bluerov2_cfd", "--initial-depth-m", "1.5",
                    "--hold-initial-depth-until-release")
    a = sim.thruster_actuator
    a.target["ver_rf"] = .6
    assert sim.state.initial_depth_runtime.request_release("queued")
    runtime = sim.steps.step_runtime
    assert runtime.mujoco.resident_loads
    apply_common_step_physics(runtime, is_paused=False, thruster_due=True,
                              thruster_dt=.01, auto_release_initial_hold=True)
    if not seed:
        assert 0 < a.rotor_rpm["ver_rf"] < rotor_rpm_from_command("ver_rf", .6, a.perf_cfg)
        return
    seeded = rotor_rpm_from_command("ver_rf", -.45, a.perf_cfg)
    assert a.rotor_rpm["ver_rf"] == pytest.approx(seeded)
    apply_common_step_physics(runtime, is_paused=False, thruster_due=True,
                              thruster_dt=.01, auto_release_initial_hold=True)
    assert seeded < a.rotor_rpm["ver_rf"] < 0


def _thrust_loads(model, data, actuator):
    """Body-frame site force and COM moment from ctrl and compiled geometry alone."""
    base = model.body("base_link").id
    force, torque = np.zeros(3), np.zeros(3)
    for name in actuator.all_thruster_names:
        aid = actuator.actuator_ids[name]
        site = model.actuator_trnid[aid, 0]
        assert model.site_bodyid[site] == base
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.site_quat[site])
        gear = model.actuator_gear[aid, :3]
        push = data.ctrl[aid] * (rotation.reshape(3, 3) @ (gear / np.linalg.norm(gear)))
        force += push
        torque += np.cross(model.site_pos[site] - model.body_ipos[base], push)
    return force, torque


def _assert_thrust_loads(model, data, actuator):
    force, torque = _thrust_loads(model, data, actuator)
    assert np.linalg.norm(force) > 1. and np.linalg.norm(torque) > .1
    np.testing.assert_allclose(actuator.last_force_body, force, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actuator.last_torque_body, torque, rtol=1e-5, atol=1e-5)
    return force


def _assert_no_thruster_diagnostics(actuator):
    assert actuator.last_static_force_n == {}
    assert actuator.last_immersion_scale == {}
    assert actuator.last_inflow_multiplier == {}


_COMMAND = dict(ver_rf=.6, ver_lf=.5, ver_rr=.3, yaw_rf=.4, yaw_lr=-.25)


def test_resident_thrust_loads_reach_debug_csv_and_descent_guard(simulator, monkeypatch, tmp_path):
    from sim.runtime.descent_contract_guard import DescentContractGuard
    from sim.runtime.simulation_step_physics import apply_common_step_physics

    path = tmp_path / "thrusters.csv"
    monkeypatch.setenv("UUV_MJ_THRUSTER_DEBUG_CSV", str(path))
    checks = []
    monkeypatch.setattr(DescentContractGuard, "check", lambda self, **values: checks.append(values))
    sim = simulator("--profile", "bluerov2_cfd", "--initial-depth-m", "2")
    a, data, model = sim.thruster_actuator, sim.data, sim.model
    runtime = sim.steps.step_runtime
    assert runtime.mujoco.resident_loads
    _assert_no_thruster_diagnostics(a)
    a.target.update(_COMMAND)
    # The host path at the same state and motor deadline is the reference.
    ref = copy(a)
    ref.data = copy(data)
    ref.state, ref.rotor_rpm, ref.force_cmd = a.state.copy(), a.rotor_rpm.copy(), a.force_cmd.copy()
    ref.perf_cfg = a.perf_cfg.copy()
    ref.last_inflow_multiplier, ref.last_axial_advance_speed_mps = {}, {}
    mujoco.mj_forward(model, ref.data)
    ref.update_forces(.05, base_id=sim.state.base_id)

    # One motor deadline, then held ticks until the next 100 Hz CSV sample.
    for tick in range(21):
        apply_common_step_physics(runtime, is_paused=False, thruster_due=tick == 0,
                                  thruster_dt=.05, auto_release_initial_hold=False)
    force = _assert_thrust_loads(model, data, a)
    np.testing.assert_allclose(a.last_force_body, ref.last_force_body, rtol=1e-4, atol=.005)
    np.testing.assert_allclose(a.last_torque_body, ref.last_torque_body, rtol=1e-4, atol=.002)
    _assert_no_thruster_diagnostics(a)

    rotation = data.xmat[sim.state.base_id].reshape(3, 3)
    assert checks[-1]["thruster_force_world_z"] == pytest.approx((rotation @ force)[2], abs=1e-4)
    assert abs(checks[-1]["thruster_force_world_z"]) > 1.

    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) >= 2
    row = rows[-1]
    np.testing.assert_allclose([float(row[f"thr_force_body_{axis}"]) for axis in "xyz"], force, atol=1e-4)
    for name in a.all_thruster_names:
        for field in ("static_force_n", "immersion_scale", "inflow_multiplier"):
            assert np.isnan(float(row[f"{name}_{field}"]))


def test_resident_thrust_loads_follow_ctrl_after_release_seed(simulator, monkeypatch):
    from sim.runtime.simulation_step_physics import apply_common_step_physics

    monkeypatch.setenv("UUV_RUN_MODE", "plant_replay")
    monkeypatch.setenv("ROS2_UUV_ALLOW_RCOUT_PLANT_OVERRIDE", "1")
    monkeypatch.setenv("UUV_REAL_START_SEED_THRUSTER_STATE", "1")
    monkeypatch.delenv("UUV_REAL_START_THRUSTER_STATE_SEED_JSON", raising=False)
    sim = simulator("--profile", "bluerov2_cfd", "--initial-depth-m", "1.5",
                    "--hold-initial-depth-until-release")
    a, data, model = sim.thruster_actuator, sim.data, sim.model
    runtime = sim.steps.step_runtime
    assert runtime.mujoco.resident_loads
    a.target.update(_COMMAND)
    assert sim.state.initial_depth_runtime.request_release("queued")
    # The seed supersedes this motor deadline.
    apply_common_step_physics(runtime, is_paused=False, thruster_due=True,
                              thruster_dt=.01, auto_release_initial_hold=True)
    assert runtime.mujoco.release_seeded
    seeded = _assert_thrust_loads(model, data, a)
    _assert_no_thruster_diagnostics(a)

    a.target.update({name: -value for name, value in _COMMAND.items()})
    apply_common_step_physics(runtime, is_paused=False, thruster_due=True,
                              thruster_dt=.1, auto_release_initial_hold=True)
    current = _assert_thrust_loads(model, data, a)
    assert np.linalg.norm(current - seeded) > 1.
    _assert_no_thruster_diagnostics(a)


def test_channel_audit_keeps_live_diagnostics_empty(monkeypatch):
    from contextlib import contextmanager
    from tools import heavy_stability

    open_assembly = heavy_stability.open_assembly

    @contextmanager
    def checked_assembly(*args, **kwargs):
        with open_assembly(*args, **kwargs) as env:
            yield env
            _assert_no_thruster_diagnostics(env["physics_setup"].physics.thruster_actuator_runtime)

    monkeypatch.setattr(heavy_stability, "open_assembly", checked_assembly)
    pulse = heavy_stability._channel_pulse("heavy", "ver_rr", 1, engine="newton-mujoco",
                                           device="cpu", command=.8, seconds=.05)
    assert pulse["force_n"] > 0
