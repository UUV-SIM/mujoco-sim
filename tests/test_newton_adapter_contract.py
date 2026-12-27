"""Contract tests for single-vehicle Newton CPU state and import mapping."""

import mujoco as mj
import numpy as np
import pytest

from physics.newton_mujoco_step import NewtonMuJoCoStep, _validate_import


pytestmark = pytest.mark.skipif(
    not mj.__version__.startswith("4.1."), reason="Newton adapter requires MuJoCo 4.1"
)


def test_nonstandard_vertical_gravity_reaches_newton(tmp_path):
    pytest.importorskip("newton")
    scene = tmp_path / "gravity.xml"
    scene.write_text("""<mujoco>
      <option gravity="0 0 -1.62" timestep="0.001"/>
      <worldbody><body name="base_link">
        <freejoint/>
        <inertial mass="2" pos="0 0 0" diaginertia="1 1 1"/>
      </body></worldbody>
    </mujoco>""")
    model = mj.MjModel.from_xml_path(str(scene))
    step = NewtonMuJoCoStep(mj, model, scene, proxy=True)
    data = mj.MjData(model)
    step.mj_step(model, data)
    np.testing.assert_allclose(data.qvel[:3], model.opt.gravity * model.opt.timestep)


@pytest.fixture
def synthetic_vehicle(tmp_path):
    pytest.importorskip("newton")
    scene = tmp_path / "vehicle.xml"
    scene.write_text("""<mujoco>
      <option timestep="0.001" integrator="implicit"/>
      <worldbody>
        <body name="synthetic_hull">
          <freejoint/>
          <inertial pos="0.1 0.02 -0.03" mass="5" diaginertia="1 1.2 1.4"/>
          <geom type="sphere" size="0.2"/>
          <site name="port" pos="0 0.3 0"/>
          <site name="starboard" pos="0 -0.3 0"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="port_motor" site="port" gear="1 0 0 0 0 0"/>
        <motor name="starboard_motor" site="starboard" gear="1 0 0 0 0 0"/>
      </actuator>
    </mujoco>""")
    model = mj.MjModel.from_xml_path(str(scene))
    return model, NewtonMuJoCoStep(mj, model, scene)


def test_synthetic_vehicle_matches_single_native_steps(synthetic_vehicle):
    model, step = synthetic_vehicle
    actual, reference = mj.MjData(model), mj.MjData(model)
    for data in (actual, reference):
        data.qpos[:7] = [0.5, -0.25, 1.0, 0.5, 0.5, -0.5, 0.5]
        data.qvel[:6] = [0.25, -0.04, 0.35, 1.0, -0.1, 0.9]
        data.xfrc_applied[1] = [2, 3, 4, -0.1, 0.2, 0.5]
        mj.mj_forward(model, data)
    for index in range(20):
        command = [2.0, -1.0] if index % 2 else [-0.5, 3.0]
        actual.ctrl[:] = reference.ctrl[:] = command
        mj.mj_step(model, reference)
        step.mj_step(model, actual)
        assert actual.time == pytest.approx((index + 1) * model.opt.timestep)
        np.testing.assert_allclose(actual.qpos, reference.qpos, atol=2e-6)
        np.testing.assert_allclose(actual.qvel, reference.qvel, atol=2e-5)


def test_import_rejects_actuator_mapping_changes(synthetic_vehicle):
    model, step = synthetic_vehicle
    converted = step.imported_model
    converted.actuator_trnid[0, 0] = converted.actuator_trnid[1, 0]
    with pytest.raises(ValueError, match="actuator sites"):
        _validate_import(mj, model, converted)


def test_import_rejects_changed_root_and_body_orientation(synthetic_vehicle):
    model, step = synthetic_vehicle
    converted = step.imported_model
    model.jnt_type[0] = mj.mjtJoint.mjJNT_HINGE
    with pytest.raises(ValueError, match="single free-root"):
        _validate_import(mj, model, converted)
    model.jnt_type[0] = mj.mjtJoint.mjJNT_FREE
    converted.body_quat[1] = [0.5, 0.5, -0.5, 0.5]
    with pytest.raises(ValueError, match="body orientation"):
        _validate_import(mj, model, converted)


def test_adapter_rejects_generalized_external_force(synthetic_vehicle):
    model, step = synthetic_vehicle
    data = mj.MjData(model)
    data.qfrc_applied[0] = 1
    with pytest.raises(ValueError, match="Cartesian loads"):
        step.mj_step(model, data)


def test_direct_controls_and_com_loads_survive_capture(synthetic_vehicle, monkeypatch):
    """Clear every command and wrench slot after a pulse, including during replay."""
    model, engine = synthetic_vehicle
    data = mj.MjData(model)

    def unexpected(*args, **kwargs):
        pytest.fail("Native MuJoCo integration is forbidden")

    monkeypatch.setattr(mj, "mj_step", unexpected)
    assert engine.device.is_cpu and not engine.solver.use_mujoco_cpu
    assert engine.data is engine.solver.mjw_data
    for tick, scale in enumerate((1., 0., -2., 0., 3.), 1):
        data.xfrc_applied[1] = np.arange(6) * scale
        data.ctrl[:] = [.7 * scale, -1.2 * scale]
        engine.mj_step(model, data)
        assert data.time == pytest.approx(tick * model.opt.timestep)
        assert engine.data.time.numpy()[0] == pytest.approx(data.time)
        np.testing.assert_array_equal(engine.data.ctrl.numpy()[0], data.ctrl.astype(np.float32))
        np.testing.assert_array_equal(engine.data.xfrc_applied.numpy()[0], data.xfrc_applied)
        assert not engine.data.qfrc_applied.numpy().any()
    assert engine.capture is not None


def test_nonfinite_external_load_stops_before_capture_replay(synthetic_vehicle):
    model, engine = synthetic_vehicle
    data = mj.MjData(model)
    for _ in range(4):
        engine.mj_step(model, data)
    data.xfrc_applied[1, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        engine.mj_step(model, data)
    assert engine.steps == 4 and data.time == pytest.approx(4 * model.opt.timestep)


def _drift_scene(tmp_path, bodies, integrator):
    """Free bodies without gravity, the first one driven along x."""
    pytest.importorskip("newton")
    scene = tmp_path / "drift.xml"
    xml = "".join(
        f'<body name="{"base_link" if i == 0 else "other"}" pos="0 {3 * i} 0"><freejoint/>'
        f'<site name="s{i}"/><inertial mass="5" pos="0 0 0" diaginertia="1 1 1"/></body>'
        for i in range(bodies))
    scene.write_text(
        f'<mujoco><option gravity="0 0 0" timestep=".002" integrator="{integrator}"/>'
        f'<worldbody>{xml}</worldbody>'
        '<actuator><motor site="s0" gear="1 0 0 0 0 0"/></actuator></mujoco>')
    model = mj.MjModel.from_xml_path(str(scene))
    return model, NewtonMuJoCoStep(mj, model, scene, composed=True)


@pytest.mark.parametrize("bodies", [1, 2])
def test_host_step_keeps_slow_translation_away_from_origin(tmp_path, bodies):
    model, step = _drift_scene(tmp_path, bodies, "implicit")
    data = mj.MjData(model)
    data.qpos[0::7] = 8.
    data.qvel[0::6] = .0004
    mj.mj_forward(model, data)
    for _ in range(1000):
        step.mj_step(model, data)
    np.testing.assert_allclose(data.qpos[0::7] - 8., .0008, rtol=1e-5)


def test_host_step_matches_native_rk4_under_constant_force(tmp_path):
    model, step = _drift_scene(tmp_path, 1, "RK4")
    assert model.opt.integrator == mj.mjtIntegrator.mjINT_RK4
    actual, reference = mj.MjData(model), mj.MjData(model)
    for data in (actual, reference):
        data.qpos[0] = 8.
        data.xfrc_applied[1, 0] = 10.
        mj.mj_forward(model, data)
    for _ in range(1000):
        mj.mj_step(model, reference)
        step.mj_step(model, actual)
    np.testing.assert_allclose(actual.qpos[:3], reference.qpos[:3], rtol=0, atol=1e-4)
