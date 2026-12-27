"""CPU Warp graph replay must match the eager MJWarp solver."""
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from physics.newton_mujoco_step import NewtonMuJoCoStep


@pytest.fixture
def captured_and_eager(tmp_path):
    pytest.importorskip("newton")
    scene = tmp_path / "contact.xml"
    scene.write_text('''<mujoco>
      <option timestep=".001" integrator="implicit"/>
      <worldbody>
        <geom name="floor" type="plane" size="4 4 .1"/>
        <body name="synthetic_hull" pos="0 0 .4">
          <freejoint/>
          <inertial pos=".1 .02 -.03" mass="5" diaginertia="1 1.2 1.4"/>
          <geom type="sphere" size=".2"/>
          <site name="port" pos="0 .3 0"/>
          <site name="starboard" pos="0 -.3 0"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="port_motor" site="port" gear="1 0 0 0 0 0"/>
        <motor name="starboard_motor" site="starboard" gear="1 0 0 0 0 0"/>
      </actuator>
    </mujoco>''')
    model = mj.MjModel.from_xml_path(str(scene))
    cached = NewtonMuJoCoStep(mj, model, scene)
    reference = NewtonMuJoCoStep(mj, model, scene)
    assert cached.capture_enabled and not cached.graph
    reference.capture_enabled = False
    return model, cached, reference


def assert_same_state(cached, reference):
    for state_name in ("src", "dst"):
        a, b = getattr(cached, state_name), getattr(reference, state_name)
        for field in ("joint_q", "joint_qd", "body_q", "body_qd"):
            np.testing.assert_array_equal(getattr(a, field).numpy(), getattr(b, field).numpy())
    for field in ("qpos", "qvel", "qacc", "ctrl", "xfrc_applied", "qfrc_applied"):
        np.testing.assert_array_equal(getattr(cached.data, field).numpy(), getattr(reference.data, field).numpy())
    np.testing.assert_array_equal(cached.data.time.numpy(), reference.data.time.numpy())
    assert cached.contact_count == reference.contact_count


def exercise(model, cached, reference, *, root_xyz, floor_z=None):
    actual, expected = mj.MjData(model), mj.MjData(model)
    rng = np.random.default_rng(1627)
    saw_contact = False
    for index in range(40):
        # Repeated externally imposed state exercises the hold and release shape.
        height = root_xyz[2] if floor_z is None or index % 2 == 0 else floor_z
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        actual.qpos[:7] = [root_xyz[0], root_xyz[1], height, *quat]
        if model.nq > 7:
            actual.qpos[7:] = rng.uniform(-.2, .2, model.nq - 7)
        actual.qvel[:] = rng.uniform(-.5, .5, model.nv)
        if index in (6, 7, 8):
            actual.qpos[:7] = [*root_xyz, 1., 0., 0., 0.]
            actual.qvel[:] = 0.
        actual.ctrl[:] = rng.uniform(-2., 2., model.nu)
        actual.xfrc_applied[1:] = rng.uniform(-1., 1., (model.nbody - 1, 6))
        actual.time = index * model.opt.timestep
        mj.mj_forward(model, actual)
        saw_contact |= actual.ncon > 0
        mj.mj_copyData(expected, model, actual)
        cached.mj_step(model, actual)
        reference.mj_step(model, expected)
        for field in ("qpos", "qvel", "qacc", "ctrl", "xfrc_applied", "qfrc_applied"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
        assert actual.time == expected.time
        assert actual.ncon == expected.ncon
        assert_same_state(cached, reference)
    assert cached.capture is not None and reference.capture is None
    return saw_contact


def test_cache_is_bitwise_equal_in_contact_and_rotating_flight(captured_and_eager):
    model, cached, reference = captured_and_eager
    assert exercise(model, cached, reference, root_xyz=[.2, -.1, .6], floor_z=.15)


def test_default_scene_is_bitwise_equal(simulator):
    sim = simulator("--engine", "newton-mujoco", "--profile", "bluerov2_cfd")
    scene = Path(__file__).resolve().parents[1] / "uuv_mujoco/scenes/bluerov2_research_pool_scene.xml"
    cached = NewtonMuJoCoStep(mj, sim.model, scene)
    reference = NewtonMuJoCoStep(mj, sim.model, scene)
    reference.capture_enabled = False
    exercise(sim.model, cached, reference, root_xyz=[-3.25, 0., -2.])


def test_resident_cpu_graph_matches_eager_without_host_loads(simulator, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected second load calculation or native integration")

    traces = []
    for capture in (False, True):
        sim = simulator("--device", "cpu", "--profile", "bluerov2_cfd")
        runtime = sim.steps.step_runtime
        driver = runtime.mujoco
        plant = driver.plant
        assert driver.resident_loads and driver.capture_enabled and not driver.graph
        assert plant.data.qpos.device.is_cpu and not plant.solver.use_mujoco_cpu
        assert plant.state.body_q.device == plant.motors.force.device == plant.device
        assert plant.hull.currents.device == plant.device
        driver.capture_enabled = capture
        monkeypatch.setattr(mj, "mj_step", unexpected)
        monkeypatch.setattr(runtime, "update_thruster_forces", unexpected)
        monkeypatch.setattr(runtime, "apply_underwater_wrench", unexpected)
        trace = []
        for i in range(8):
            sim.steps.run_step(True, publish_ros=False)
            assert plant.steps == i
            sim.steps.run_step(False, publish_ros=False)
            assert plant.steps == i + 1 and plant.frame.status[1] == i + 1
            trace.append(plant.view.copy())
        assert len(plant.graphs) == (2 if capture else 0)
        traces.append(trace)
    np.testing.assert_array_equal(*traces)
