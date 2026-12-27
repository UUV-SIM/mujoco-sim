"""Energy, frame and failure boundaries for the optional offline load paths."""

import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from uuv_mujoco.sim.physics.experimental_loads import (
    AxialDisk, TensionLine, transfer_wrench,
)


def test_transfer_is_power_neutral():
    for v in np.random.default_rng(28).normal(size=(100, 6)):
        f = transfer_wrench(v, (-2., 4.))
        assert abs(v @ f) < 1.e-12
    assert not transfer_wrench(np.zeros(6), (2., 4.)).any()
    with pytest.raises(ValueError):
        transfer_wrench(np.zeros(6), (np.nan, 1.))


def test_line_geometry_velocity_and_slack():
    line = TensionLine((0., 2., 0.), (-.2, 0., 0.), 1., 100., 10., 150.)
    at = np.array([.2, 0., 0.])
    force, moment = line.wrench(at, np.eye(3), np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(force, [0., 100., 0.])
    np.testing.assert_allclose(moment, [0., 0., -20.])
    f, _ = line.wrench(at, np.eye(3), np.zeros(3), [0., 0., 2.])
    assert f[1] == pytest.approx(104.)
    for loc, speed in [([.2, 1.5, 0.], -50.), ([.2, 0., 0.], 50.)]:
        np.testing.assert_allclose(line.wrench(loc, np.eye(3), [0., speed, 0.], np.zeros(3)), 0.)
    assert line.wrench(at, np.eye(3), [0., -100., 0.], np.zeros(3))[0][1] == 150.
    with pytest.raises(ValueError):
        TensionLine((0., 0., 0.), (0., 0., 0.), -1., 1., 1., 1.)


def test_line_rotation_covariance():
    R = Rotation.from_euler('xyz', [.3, -.4, .5]).as_matrix()
    a, r = np.array([1., 2., .6]), np.array([-.1, .05, .02])
    x, v, omega = np.array([.2, .1, .6]), np.array([.3, -.4, .2]), np.array([.2, .5, -.1])
    def sample(A):
        return TensionLine(A @ a, r, 1., 20., 3., 80.).wrench(A @ x, A, A @ v, omega)
    np.testing.assert_allclose(sample(R), np.asarray(sample(np.eye(3))) @ R.T, atol=1.e-12)


def test_disk_sign_and_bounds():
    disk = AxialDisk(.076, 1000., .35)
    assert disk.multiplier(0., -1.) == 1.
    assert disk.multiplier(-20., -1.) == disk.multiplier(20., 1.) < 1.
    assert disk.multiplier(20., -1.) > 1.
    assert disk.multiplier(20., 0.) == 1.
    assert disk.multiplier(20., 1.e6) == .45
    assert disk.multiplier(20., -1.e6) == 1.20
    with pytest.raises(ValueError):
        disk.multiplier(20., float('nan'))
    with pytest.raises(ValueError):
        AxialDisk(0., 1000., .35)


def test_no_double_inflow_even_at_neutral():
    from sim.runtime.thruster_actuator_inflow import force_with_local_inflow

    with pytest.raises(ValueError, match="Only one"):
        force_with_local_inflow(
            SimpleNamespace(axial_disk=AxialDisk(.076, 1000., .35)),
            name="yaw_rf", aid=0, sid=0, base_id=1, base_rot=np.eye(3),
            static_force_n=0., command_fraction=0., config=SimpleNamespace(enabled=True),
        )


HOOKS = ("transverse_disk", "body_transfer", "tension_line", "axial_disk")
OPTIONS = [
    "--headless", "--profile", "bluerov2_cad",
    "--initial-depth-m", "2", "--hold-initial-depth-until-release",
]


def _hook(name, calls):
    """Return a zero-load stand-in that records each evaluation."""
    def hit(value):
        calls.append(name)
        return value

    if name == "body_transfer":
        return (0., 0.)
    if name == "axial_disk":
        return SimpleNamespace(multiplier=lambda force, speed: hit(1.))
    if name == "tension_line":
        return SimpleNamespace(wrench=lambda *args: hit((np.zeros(3), np.zeros(3))))
    return SimpleNamespace(wrench=lambda nu, ctrl: hit(np.zeros(6)))


def _attach(physics, name, value):
    owner = physics.thruster_actuator_runtime if name == "axial_disk" else physics.underwater_wrench_runtime
    setattr(owner, name, value)


@pytest.mark.parametrize("name", HOOKS)
def test_hook_attached_before_step_setup_selects_host_loads(monkeypatch, name):
    from tools.vehicle_trial import load_plant
    from uuv_mujoco.assembly_runtime import _runner_imports

    calls = []
    with monkeypatch.context() as patch, _runner_imports() as runner:
        from sim.runtime import underwater_hydrodynamics_runtime as loads

        create = runner.create_runner_step_setup

        def attach(**kwargs):
            _attach(kwargs["physics_setup"].physics, name, _hook(name, calls))
            return create(**kwargs)

        patch.setattr(runner, "create_runner_step_setup", attach)
        patch.setattr(loads, "transfer_wrench",
                      lambda nu, coefficients: calls.append("body_transfer") or np.zeros(6))
        _, initial, _, setup, steps, _ = load_plant(OPTIONS)
        assert not steps.step_runtime.mujoco.resident_loads
        plant = setup.physics.sitl_servo_runtime
        plant.on_packet([1600] * 6)
        assert initial.initial_depth_runtime.release("hook test")
        for _ in range(40):
            plant.last_wall["value"] = time.monotonic()
            steps.run_step(False, publish_ros=False)
    assert name in calls


@pytest.mark.parametrize("name", HOOKS)
def test_hook_attached_after_step_setup_raises_before_the_step(name):
    from tools.vehicle_trial import load_plant

    _, initial, _, setup, steps, _ = load_plant(OPTIONS)
    driver = steps.step_runtime.mujoco
    assert driver.resident_loads
    steps.run_step(False, publish_ros=False)
    stamp, count = initial.data.time, driver.plant.steps
    _attach(setup.physics, name, _hook(name, []))
    with pytest.raises(ValueError, match=f"{name}; attach before step setup"):
        steps.run_step(False, publish_ros=False)
    assert initial.data.time == stamp and driver.plant.steps == count


def test_late_hook_leaves_added_mass_history_untouched():
    from physics.newton_cuda_step import NewtonCudaStep

    recorded = []
    driver = NewtonCudaStep.__new__(NewtonCudaStep)
    driver.plant = SimpleNamespace(dt=.0005, seed=lambda data: None,
                                   hull=SimpleNamespace(set_history_interval=recorded.append))
    driver.wrench = SimpleNamespace(initial_depth_hold={"active": False}, tension_line=object())
    driver.was_held, driver._inertia_paused, driver._inertia_previous_time = True, False, None
    with pytest.raises(ValueError, match="attach before step setup"):
        driver._prepare_with_inertia(SimpleNamespace(time=0., qpos=None, qvel=None), False, 0.)
    assert recorded == [] and driver._inertia_previous_time is None


@pytest.mark.parametrize("name", HOOKS)
@pytest.mark.parametrize("path", ["direct_forces", "cpu_fluid", "no_custom_hydrodynamics"])
def test_setup_rejects_only_the_terms_the_host_path_skips(path, name):
    from sim.runtime.runner_step_setup import _host_loads

    wrench = SimpleNamespace(cpu_fluid=object() if path == "cpu_fluid" else None,
                             use_custom_hydrodynamics=path != "no_custom_hydrodynamics")
    physics = SimpleNamespace(underwater_wrench_runtime=wrench, thruster_actuator_runtime=SimpleNamespace())
    _attach(physics, name, object())
    args = SimpleNamespace(vehicle="custom", setup=SimpleNamespace(
        direct_force_dt=.0005 if path == "direct_forces" else None))
    skipped = (path == "direct_forces"
               or path == "cpu_fluid" and name != "axial_disk"
               or path == "no_custom_hydrodynamics" and name == "transverse_disk")
    if skipped:
        with pytest.raises(ValueError, match=f"No load path evaluates {name}"):
            _host_loads(args, physics)
    else:
        assert _host_loads(args, physics)


@pytest.mark.parametrize("name", HOOKS)
def test_resident_kernels_name_each_hook(name):
    from physics.warp_t200 import unsupported_t200_features
    from physics.warp_vehicle_hull import unsupported_hull_features

    wrench = SimpleNamespace(
        hydrodynamics=SimpleNamespace(current_field_runtime=SimpleNamespace(
            field=SimpleNamespace(config=SimpleNamespace(active=False)))),
        hydrostatic=SimpleNamespace(active_body_components=False, active_buoyancy_points=False,
                                    hydrostatic_restoring_active=False),
    )
    surfaces = ("rpm_surface", "force_surface", "current_surface", "voltage_grid", "pwm")
    actuator = SimpleNamespace(surface_height_sampler=None,
                               perf_cfg=dict.fromkeys(surfaces + ("active", "direct"), True))
    physics = SimpleNamespace(underwater_wrench_runtime=wrench, thruster_actuator_runtime=actuator)
    assert unsupported_hull_features(wrench) + unsupported_t200_features(actuator) == []
    _attach(physics, name, object())
    reasons = unsupported_hull_features(wrench) + unsupported_t200_features(actuator)
    assert len(reasons) == 1 and reasons[0].startswith(name)
