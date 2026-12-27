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


def test_paused_water_memory_preserves_the_next_free_step(monkeypatch):
    def motion(pauses):
        memory = PlanarFluidMemory(8., .08, .25)
        _, initial, _, setup, steps, _ = load_with_memory(monkeypatch, memory)
        assert not steps.step_runtime.mujoco.resident_loads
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


def test_late_attachment_to_resident_loads_fails():
    _, initial, _, setup, steps, _ = load_plant(OPTIONS)
    assert steps.step_runtime.mujoco.resident_loads
    assert initial.initial_depth_runtime.release("test late attachment")
    setup.physics.underwater_wrench_runtime.planar_fluid_memory = PlanarFluidMemory(8., .08, .25)
    stamp = initial.data.time
    with pytest.raises(ValueError, match="before creating the step setup"):
        steps.run_step(False, publish_ros=False)
    assert initial.data.time == stamp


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
