"""Dissipation and release invariants for the optional horizontal water state."""
import time
from types import SimpleNamespace

import numpy as np
import pytest

from tools.vehicle_trial import load_plant
from uuv_mujoco.assembly_runtime import _runner_imports
from uuv_mujoco.sim.physics.planar_fluid_memory import PlanarFluidMemory

OPTIONS = [
    "--headless", "--profile", "bluerov2_cad",
    "--initial-depth-m", "2", "--hold-initial-depth-until-release",
    "--release-linear-velocity-body", ".23", "-.12", ".02",
]


def load_with_memory(monkeypatch, memory):
    """Attach the water state between physics setup and load path selection."""
    with monkeypatch.context() as patch, _runner_imports() as runner:
        create = runner.create_runner_step_setup

        def attach(**kwargs):
            kwargs["physics_setup"].physics.underwater_wrench_runtime.planar_fluid_memory = memory
            return create(**kwargs)

        patch.setattr(runner, "create_runner_step_setup", attach)
        return load_plant(OPTIONS)


def test_coast_and_dissipation():
    m = PlanarFluidMemory(20., .1, .25)
    rng = np.random.default_rng(8)
    dt = .0005
    for i in range(300):
        a = .03*i
        axes = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)], [0., 0.]])
        v = rng.normal(size=2) * .25
        energy = m.energy
        damping = np.array([84., 77.])
        drag = m.force(i*dt, dt, axes, v, damping, 1.)
        if i:
            assert dt*(drag@v) + m.energy-energy <= 1.e-10
    m.reset()
    np.testing.assert_allclose(m.force(0., dt, axes, [.05, 0.], damping, 1.), [-1.176, 0.], atol=1.e-13)


def test_clock_gap_and_dry_reset():
    m = PlanarFluidMemory(20., .1, .25)
    def step(t, x=1., fraction=1.):
        return m.force(t, .0005, np.eye(3)[:, :2], [x, 0.], np.ones(2)*fraction, fraction)
    step(0.)
    assert step(.0005, 0.)[0] > 0.
    np.testing.assert_allclose(step(.02, 0.), 0.)
    step(.0205)
    np.testing.assert_allclose(step(.021, 0., 0.), 0.)
    assert m.energy == 0.
    with pytest.raises(ValueError):
        step(.022, np.nan)
    with pytest.raises(ValueError):
        PlanarFluidMemory(-1., .1, .25)
    with pytest.raises(ValueError):
        step(float('nan'))


def test_resident_planar_force_with_yaw_asymmetry(monkeypatch):
    from unittest.mock import patch

    from sim.runtime import underwater_hydrodynamics_custom as custom
    from sim.runtime import underwater_hydrostatic_runtime as hydrostatic

    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    dynamics = SimpleNamespace(
        coupled=None, added_mass_diag=np.zeros(6), heave_damping_scale=1.,
        linear_damping_diag=np.array([10., 20., 1., 1., 1., 1.]),
        quadratic_damping_diag=np.zeros(6), yaw_damping_asymmetry=.3,
    )
    runtime = SimpleNamespace(
        base_id=0, hydrodynamics=dynamics, initial_depth_hold={},
        data=SimpleNamespace(time=0., xmat=[rotation], xipos=[np.zeros(3)]),
        base_origin_world=lambda: np.zeros(3),
        body_velocity_local=lambda: (np.array([.1, -.1, .15]), np.array([.2, -.3, -.4])),
    )
    currents = SimpleNamespace(numpy=lambda: np.array([[.02, .04, .05]]))
    hull = SimpleNamespace(dynamics=dynamics, currents=currents)
    monkeypatch.setattr(hydrostatic, "apply_hydrostatic_wrench",
                        lambda *args, **kwargs: SimpleNamespace(submerged=1.))
    memory = PlanarFluidMemory(8., .08, .25)
    with patch.object(custom, "damping_coefficients", wraps=custom.damping_coefficients) as damping:
        force = custom._resident_planar_force(runtime, memory, hull, .0005)

    np.testing.assert_allclose(damping.call_args.args[1], [.06, -.08, .1, .2, -.3, -.4])
    # At release, 0.1 m/s slip relative to the current leaves 46% of linear drag.
    correction = .54 * np.array([10., 20.]) * [.06, -.08]
    np.testing.assert_allclose(force, rotation[:, :2] @ correction)


@pytest.mark.parametrize("resident", [False, True])
def test_paused_water_memory_preserves_the_next_free_step(monkeypatch, resident):
    def motion(pauses):
        memory = PlanarFluidMemory(8., .08, .25)
        if resident:
            _, initial, _, setup, steps, _ = load_plant(OPTIONS)
            setup.physics.underwater_wrench_runtime.planar_fluid_memory = memory
        else:
            _, initial, _, setup, steps, _ = load_with_memory(monkeypatch, memory)
        assert steps.step_runtime.mujoco.resident_loads is resident
        plant = setup.physics.sitl_servo_runtime
        plant.on_packet([1500] * 6)
        assert initial.initial_depth_runtime.release("test pause")
        data = initial.data

        def step(paused):
            plant.last_wall["value"] = time.monotonic()
            steps.run_step(paused, publish_ros=False)

        step(False)
        assert memory.last is not None and memory.energy > 0.
        water, last, stamp = memory.water.copy(), memory.last, data.time
        for _ in range(pauses):
            step(True)
            np.testing.assert_array_equal(memory.water, water)
            assert memory.last == last and data.time == stamp
        step(False)
        assert memory.last == stamp and data.time > stamp
        with pytest.raises(ValueError, match="clock"):
            memory.force(stamp, initial.model.opt.timestep, np.eye(3)[:, :2],
                         [.2, 0.], np.ones(2), 1.)
        return np.r_[data.qpos, data.qvel, memory.water, memory.last]

    np.testing.assert_allclose(motion(2), motion(0), rtol=0., atol=1.e-12)


def test_late_attachment_to_coupled_resident_loads_fails():
    from uuv_mujoco.assembly_runtime import advance_assembly, open_assembly
    from uuv_mujoco.station_setup import Setup

    with open_assembly(Setup().scene_config(), profile="bluerov2_r147_moment", device="cpu") as env:
        runtime = env["step_setup"].step_runtime
        assert runtime.mujoco.resident_loads
        plant = runtime.mujoco.plant
        assert plant.hull.dynamics.coupled is not None
        advance_assembly(runtime, lambda: None)
        stamp, steps = runtime.data.time, plant.steps
        wrench = env["physics_setup"].physics.underwater_wrench_runtime
        wrench.planar_fluid_memory = PlanarFluidMemory(8., .08, .25)
        with pytest.raises(ValueError, match="requires diagonal hull damping"):
            advance_assembly(runtime, lambda: None)
        assert runtime.data.time == stamp and plant.steps == steps
        assert wrench.planar_fluid_memory.last is None


@pytest.mark.parametrize("changes, direct_force_dt", [
    (dict(cpu_fluid=object()), None),
    (dict(use_custom_hydrodynamics=False), None),
    ({}, .0005),
])
def test_unsupported_load_owner_rejects_water_memory(changes, direct_force_dt):
    from sim.runtime.runner_step_setup import _host_loads

    wrench = SimpleNamespace(planar_fluid_memory=object(), cpu_fluid=None,
                             use_custom_hydrodynamics=True)
    vars(wrench).update(changes)
    args = SimpleNamespace(setup=SimpleNamespace(direct_force_dt=direct_force_dt))
    with pytest.raises(ValueError, match="requires custom host hydrodynamics"):
        _host_loads(args, SimpleNamespace(underwater_wrench_runtime=wrench))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_late_memory_changes_only_linear_drag_and_survives_capture(device):
    if device == "cuda" and not pytest.importorskip("warp").is_cuda_available():
        pytest.skip("CUDA unavailable")
    _, initial, _, setup, steps, _ = load_plant([
        "--headless", "--device", device, "--profile", "bluerov2_cad",
        "--initial-depth-m", "2", "--hold-initial-depth-until-release",
        "--release-linear-velocity-body", ".1", "-.05", "0",
    ])
    driver = steps.step_runtime.mujoco
    plant = driver.plant
    runtime = setup.physics.underwater_wrench_runtime
    data = initial.data
    assert driver.resident_loads and plant.device.is_cuda == (device == "cuda")
    assert not plant.solver.use_mujoco_cpu
    for _ in range(4):
        steps.run_step(False, publish_ros=False)
    assert len(plant.graphs) == 2 and plant.planar_force is None

    memory = runtime.planar_fluid_memory = PlanarFluidMemory(8., .08, .25)
    memory.water.fill(1.)
    steps.run_step(False, publish_ros=False)
    assert memory.energy == 0. and memory.last is None
    setup.physics.sitl_servo_runtime.on_packet([1500] * 6)
    assert initial.initial_depth_runtime.release("memory test")
    reference = PlanarFluidMemory(8., .08, .25)
    for tick in range(6):
        stamp = data.time
        rotation = data.xmat[runtime.base_id].reshape(3, 3).copy()
        velocity = runtime.body_velocity_local()[0][:2]
        hyd = runtime.hydrodynamics
        linear = hyd.linear_damping_diag[:2]
        ordinary = -linear * velocity
        expected = ordinary
        if tick == 5:
            runtime.planar_fluid_memory = None
        else:
            expected = reference.force(stamp, initial.model.opt.timestep, rotation[:, :2],
                                       velocity, linear, 1.)
            if tick == 0:
                assert np.linalg.norm(expected - ordinary) > .01
        expected -= hyd.quadratic_damping_diag[:2] * np.abs(velocity) * velocity
        steps.run_step(False, publish_ros=False)
        actual = rotation.T @ data.xfrc_applied[runtime.base_id, :3]
        np.testing.assert_allclose(actual[:2], expected, atol=2.e-5)
        assert memory.last == reference.last
        np.testing.assert_allclose(memory.water, reference.water, atol=1.e-12)
    assert plant.planar_force is None
