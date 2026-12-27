"""Engine dispatch, converted geometry and wall-clock reporting contracts."""

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from physics.engines import DEFAULT_ENGINE, ENGINES, require_engine, select_engine
from tools.step_report import summarize


SCENES = Path(__file__).resolve().parents[1] / "uuv_mujoco/scenes"


def test_only_solver_for_all_routes():
    assert ENGINES == (DEFAULT_ENGINE,) == ("newton-mujoco",)
    assert require_engine() == require_engine(DEFAULT_ENGINE) == DEFAULT_ENGINE
    for override in ({}, dict(ros2=True), dict(fluid_model="current"), dict(vehicle="custom"),
                     dict(scene=SCENES / "bluerov2_dfki_scene.xml"), dict(engine=DEFAULT_ENGINE)):
        for device in ("cpu", "cuda"):
            args = SimpleNamespace(device=device, **override)
            assert select_engine(args) == select_engine(args, replay=True) == DEFAULT_ENGINE


@pytest.mark.parametrize("obsolete", ["mujoco", "newton", "legacy", "", False, "unknown"])
def test_obsolete_engine_never_redirects(obsolete):
    for device in ("cpu", "cuda"):
        with pytest.raises(ValueError, match="newton-mujoco"):
            select_engine(SimpleNamespace(engine=obsolete, device=device), replay=True)


def test_native_module_cannot_advance_guarded_runtime():
    from sim.runtime.physics_step_guard import step_with_reset_guard
    model = mj.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    data = mj.MjData(model)
    with pytest.raises(ValueError, match="SolverMuJoCo"):
        step_with_reset_guard(mj, model, data)
    assert data.time == 0.


def test_default_steps_once_and_no_mjcf_sensor_fallback(simulator):
    from physics.engines import warp_plant
    run = simulator()
    driver = run.steps.step_runtime.mujoco
    plant = warp_plant(driver, "cpu", False)
    assert driver.resident_loads and plant.data.qpos.device.is_cpu
    assert run.model.nsensor == plant.solver.mj_model.nsensor == 0
    assert not run.model.opt.density and not run.model.opt.viscosity
    assert not plant.solver.mj_model.opt.density and not plant.solver.mj_model.opt.viscosity
    run.steps.run_step(True, publish_ros=False)
    assert run.data.time == 0
    run.steps.run_step(False, publish_ros=False)
    assert run.data.time == pytest.approx(.0005)
    assert plant.steps == 1
    assert plant.data.time.numpy()[0] == pytest.approx(run.data.time)


# World twist: forward, lateral, heave [m/s], roll, pitch, yaw [rad/s].
@pytest.mark.parametrize("name, yaw_rate, axis, extra", [
    ("HEAVE_EXTRA_DAMPING_N_PER_MPS", 0., 2, -10. * .2),
    ("HYDRO_PITCH_MOMENT_COEFF", 0., 4, 10. * .5**2),
    ("HYDRO_VERTICAL_LIFT_COEFF", 0., 2, 10. * .5**2),
    ("HYDRO_YAWRATE_HEAVE_POS_COEFF", .4, 2, -10. * .5 * .4),
    ("HYDRO_YAWRATE_HEAVE_NEG_COEFF", -.4, 2, 10. * .5 * .4),
])
def test_host_only_hull_override_selects_host_loads(simulator, monkeypatch, name, yaw_rate, axis, extra):
    def first_step():
        run = simulator()
        run.data.qpos[2] = -2.
        run.data.qvel[:6] = .5, 0., .2, 0., 0., yaw_rate
        mj.mj_forward(run.model, run.data)
        run.steps.run_step(False, publish_ros=False)
        assert run.data.time == pytest.approx(run.model.opt.timestep)
        base = mj.mj_name2id(run.model, mj.mjtObj.mjOBJ_BODY, "base_link")
        return run.steps.step_runtime.mujoco.resident_loads, run.data.xfrc_applied[base].copy()

    resident, plain = first_step()
    assert resident
    monkeypatch.setenv("UUV_" + name, "10")
    resident, loaded = first_step()
    assert not resident
    expected = np.zeros(6)
    expected[axis] = extra
    np.testing.assert_allclose(loaded - plain, expected, atol=1e-4)


def test_direct_resident_hull_still_rejects_host_only_terms(simulator, monkeypatch):
    from physics.warp_vehicle_hull import WarpVehicleHull
    from sim.runtime import runner_step_setup

    seen, choose = [], runner_step_setup._host_loads

    def record(args, physics):
        seen.append(physics.underwater_wrench_runtime)
        return choose(args, physics)

    monkeypatch.setattr(runner_step_setup, "_host_loads", record)
    monkeypatch.setenv("UUV_HEAVE_EXTRA_DAMPING_N_PER_MPS", "10")
    simulator()
    with pytest.raises(ValueError, match="Unsupported Warp hull features: heave_extra_damping_n_per_mps$"):
        WarpVehicleHull(seen[0], np.array([0]), "cpu")


def test_thrust_curves_without_current_use_host_loads(simulator, tmp_path):
    source = SCENES.parent / "config/thruster_performance.json"
    payload = json.loads(source.read_text())
    for curve in payload["curves"]:
        curve.pop("current_a", None)
    path = tmp_path / "thrust_only.json"
    path.write_text(json.dumps(payload))
    run = simulator("--thruster-perf-file", str(path))
    assert not run.steps.step_runtime.mujoco.resident_loads
    run.steps.run_step(False, publish_ros=False)
    assert run.data.time == pytest.approx(run.model.opt.timestep)


def test_dfki_plane_contact_and_guard_against_wrong_floor():
    from physics.newton_mujoco_step import NewtonMuJoCoStep, _validate_import
    path = SCENES / "bluerov2_dfki_scene.xml"
    model = mj.MjModel.from_xml_path(str(path))
    model.opt.density = model.opt.viscosity = 0.
    model.opt.timestep = .001
    engine = NewtonMuJoCoStep(mj, model, path)
    data, ref = mj.MjData(model), mj.MjData(model)
    for state in (ref, data):
        state.qpos[2] = float(np.float32(-7.91))
        mj.mj_forward(model, state)
    mj.mj_step(model, ref)
    engine.mj_step(model, data)
    assert data.ncon and engine.contact_count
    assert engine.solver.mjw_model.is_sparse
    # The flat impact excites a small float32 roll residual on MJWarp.
    np.testing.assert_allclose(data.qvel, ref.qvel, atol=3e-5)
    engine.imported_model.geom_pos[0, 2] += .05
    with pytest.raises(ValueError, match="geom_pos"):
        _validate_import(mj, model, engine.imported_model)


@pytest.mark.parametrize("failure", ["warning", "double_step"])
def test_solver_warning_stops_before_next_command(tmp_path, monkeypatch, failure):
    from sim.runtime import physics_step_guard as guard
    monkeypatch.setattr(guard, "__file__", str(tmp_path/"a/b/guard.py"))
    model = mj.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    data, other = mj.MjData(model), mj.MjData(model)

    def advance(model, data):
        data.time += model.opt.timestep
        if failure == "double_step":
            data.time += model.opt.timestep
        else:
            other.warning[mj.mjtWarning.mjWARN_BADQACC].number += 1

    adapter = SimpleNamespace(newton_mujoco=True, mjtWarning=mj.mjtWarning, warning_data=other, mj_step=advance)
    with pytest.raises(RuntimeError, match="Physics instability"):
        guard.step_with_reset_guard(adapter, model, data)
    assert len(list(tmp_path.rglob("*.npz"))) == 1


def test_step_timing_distinguishes_latency_and_throughput(tmp_path):
    from sim.runtime.step_trace import StepTrace
    path = tmp_path / "trace"
    trace = StepTrace(path, .0005)
    for i in range(1024):
        start = i * .0005
        trace.record(start, start, start + .00025)
    report = summarize(path, 0, .5)
    assert report["hz"] == 2000
    assert report["compute_ms"]["p99"] == pytest.approx(.25)
    assert report["late_finishes"] == report["compute_over_budget"] == 0
    with pytest.raises(ValueError, match="more seconds"):
        summarize(path, 0, 1.)
    with pytest.raises(FileExistsError):
        StepTrace(path, .0005)


@pytest.mark.parametrize("field", ["qpos", "qvel", "qacc", "time"])
def test_small_vector_guard_saves_the_finite_state_before_failure(tmp_path, monkeypatch, field):
    from sim.runtime import physics_step_guard as guard
    monkeypatch.setattr(guard, "__file__", str(tmp_path/"a/b/guard.py"))
    model = mj.MjModel.from_xml_path(str(SCENES / "bluerov2_research_pool_scene.xml"))
    data = mj.MjData(model)
    data.qvel[2] = .2
    data.ctrl[:] = .1
    previous = {key: getattr(data, key).copy() for key in (
        "qpos", "qvel", "qacc", "qacc_warmstart", "ctrl", "eq_active", "xfrc_applied", "qfrc_applied",
    )}

    def advance(model, data):
        data.time += model.opt.timestep
        data.ctrl[:] = 0.
        if field == "time":
            data.time = np.inf
        else:
            getattr(data, field)[-1] = np.nan

    adapter = SimpleNamespace(newton_mujoco=True, mjtWarning=mj.mjtWarning, mj_step=advance)
    with pytest.raises(RuntimeError, match="Physics instability"):
        guard.step_with_reset_guard(adapter, model, data)
    with np.load(next(tmp_path.rglob("*.npz"))) as saved:
        for key, value in previous.items():
            np.testing.assert_array_equal(saved[key], value)


@pytest.mark.parametrize("joint", ["free", "slide"])
def test_research_proxy_preserves_one_axis_and_free_body_loads(tmp_path, joint):
    from physics.newton_mujoco_step import NewtonMuJoCoStep

    scene = tmp_path / "proxy.xml"
    slide = joint == "slide"
    joint_xml = '<joint type="slide" axis="1 0 0"/>' if slide else "<freejoint/>"
    site = '<site name="motor"/>' if slide else ""
    motors = '<actuator><motor name="thrust" site="motor" gear="1 0 0 0 0 0"/></actuator>' if slide else ""
    scene.write_text(f"""<mujoco><option gravity="0 0 0" timestep=".001"/>
        <worldbody><body name="base_link">{joint_xml}
        <inertial mass="2" pos="0 0 0" diaginertia="1 1 1"/>{site}
        </body></worldbody>{motors}</mujoco>""")
    model = mj.MjModel.from_xml_path(str(scene))
    step = NewtonMuJoCoStep(mj, model, scene, proxy=True)
    for force in (2., -1.):
        data = mj.MjData(model)
        data.xfrc_applied[1, 0] = force
        data.ctrl[:] = 3.
        step.mj_step(model, data)
        assert step.data.time.numpy()[0] == pytest.approx(.001)
        assert data.time == pytest.approx(.001)
        assert data.qvel[0] == pytest.approx((force + 3. * slide) * .001 / 2)
        np.testing.assert_allclose(data.qvel[1:], 0.)


@pytest.mark.parametrize("device,graph", [("cpu", False), ("cuda", False), ("cuda", True)])
def test_direct_force_controller_preserves_clock_and_single_load_owner(monkeypatch, device, graph):
    from uuv_mujoco.assembly_runtime import open_assembly
    from uuv_mujoco.station_setup import Setup

    if device == "cuda" and not pytest.importorskip("warp").is_cuda_available():
        pytest.skip("Requires CUDA hardware")

    def unexpected(*_):
        pytest.fail("Extra T200 or hull force evaluation")

    with open_assembly(Setup().scene_config(), device=device, controller="direct-force",
                       cuda_graph=graph) as env:
        runtime = env["step_setup"].step_runtime
        step = runtime.mujoco
        assert not step.solver.use_mujoco_cpu
        assert step.device.is_cuda == (device == "cuda")
        assert not step.resident_loads
        monkeypatch.setattr(runtime, "update_thruster_forces", unexpected)
        monkeypatch.setattr(runtime, "apply_underwater_wrench", unexpected)
        control = runtime.direct_forces
        control.set_forces(np.ones(len(control.channels)))
        dt = runtime.model.opt.timestep
        for tick in range(5):
            env["step_setup"].run_step(True, publish_ros=False)
            assert runtime.data.time == pytest.approx(tick * dt)
            env["step_setup"].run_step(False, publish_ros=False)
            assert runtime.data.time == pytest.approx((tick + 1) * dt)
            assert runtime.contact_counts["steps"] == tick + 1
            np.testing.assert_allclose(runtime.data.ctrl[control.indices],
                                       -np.expm1(-(tick + 1) * dt / .055), atol=1.e-7)
        assert step.steps == 5 and (step.capture is not None) == (device == "cpu" or graph)


def test_ellipsoid_uses_runtime_model_for_mutable_wind_and_fluid(simulator):
    sim = simulator("--fluid-model", "ellipsoid")
    driver = sim.steps.step_runtime.mujoco
    assert not driver.solver.use_mujoco_cpu and driver.fluid and not driver.resident_loads
    assert sim.model.opt.density > 0
    sim.data.qvel[0] = .2
    mj.mj_forward(sim.model, sim.data)
    sim.steps.run_step(False, publish_ros=False)
    assert driver.data.time.numpy()[0] == pytest.approx(sim.model.opt.timestep)
    assert sim.data.time == pytest.approx(sim.model.opt.timestep)
    assert sim.data.qfrc_fluid[0] < 0.
