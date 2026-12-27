import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from uuv_mujoco.physics.newton_mujoco_step import NewtonMuJoCoStep
from uuv_mujoco.subsea.arm import Arm, add_arm


def fixture(kind, *, scene=None, gravity="0 0 -9.81"):
    root = ET.fromstring('<mujoco><compiler angle="radian"/><option timestep="0.002" gravity="0 0 -9.81"/><worldbody><body name="base_link"><freejoint/><geom type="sphere" size=".05" mass="10"/></body></worldbody><actuator/></mujoco>')
    add_arm(root, root.find('./worldbody/body'), kind)
    root.find("option").set("gravity", gravity)
    xml = ET.tostring(root, encoding="unicode")
    if scene is not None:
        scene.write_text(xml)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, Arm(model, kind)


@pytest.mark.parametrize('kind', ['none', 'gripper', 'arm'])
def test_compile_and_state(kind):
    _model, data, arm = fixture(kind)
    arm.apply(data, [0, 0, 0])
    assert len(arm.state(data)['joints']) == (4 if kind == 'arm' else 0)
    if kind != 'none':
        assert data.site('tool_tip').xpos[0] == pytest.approx(.785 if kind == 'arm' else .319)
        assert data.xfrc_applied[:, 2].sum() > 0


def moving_fixture(kind, tmp_path, **options):
    path = tmp_path / "arm.xml"
    model, data, arm = fixture(kind, scene=path, **options)
    step = NewtonMuJoCoStep(mujoco, model, path, composed=True)
    arm.contact_samples = step.contact_samples
    return model, data, arm, step


def test_jaws_open_and_close_and_disabled(tmp_path):
    model, data, arm, step = moving_fixture("gripper", tmp_path)
    arm.command(pwm=1900)
    for _ in range(1000):
        data.xfrc_applied[:] = 0
        arm.apply(data, [0, 0, 0])
        step.mj_step(model, data)
    assert arm.state(data)['aperture_mm'] > 55
    arm.command(pwm=1100)
    for _ in range(1000):
        data.xfrc_applied[:] = 0
        arm.apply(data, [0, 0, 0])
        step.mj_step(model, data)
    assert arm.state(data)['aperture_mm'] < 15
    arm.command(enabled=False)
    arm.apply(data, [0, 0, 0])
    assert np.all(data.ctrl[arm.jaw_motors] == 0)


def test_arm_controls_and_bounds():
    _model, data, arm = fixture('arm')
    arm.command([4, -4, 4, 4])
    assert np.allclose(arm.target, [1.2, -1, 1.4, 3])
    arm.apply(data, [0, 0, 0])
    assert np.all(np.sign(data.ctrl[arm.motors]) == [1, -1, 1, 1])
    with pytest.raises(ValueError):
        arm.command([1])

@pytest.mark.parametrize('pwm,sign', [(1469, -1), (1470, 0), (1500, 0), (1530, 0), (1531, 1)])
def test_pwm_boundary_and_stop(pwm, sign):
    model, data, arm = fixture('gripper')
    for joint in arm.jaws:
        data.qpos[model.jnt_qposadr[joint]] = .013
    arm.command(pwm=pwm)
    arm.apply(data, [0, 0, 0])
    arm.apply(data, [0, 0, 0])
    assert np.sign(data.ctrl[arm.jaw_motors[0]]) == sign
    arm.command(pwm=1500)
    arm.apply(data, [0, 0, 0])
    assert data.ctrl[arm.jaw_motors[0]] == pytest.approx(0)


def test_payload_mass_and_buoyancy():
    model, data, arm = fixture('gripper')
    model.opt.gravity[:] = [0, 0, -9.81]
    mujoco.mj_forward(model, data)
    ids = [model.body(n).id for n in ('arm_tool', 'arm_piston', 'jaw_left', 'jaw_right')]
    assert sum(model.body_mass[i] for i in ids) == pytest.approx(.524)
    assert sum(arm.buoyant_mass[i] for i in ids) == pytest.approx(.257)
    arm.apply(data, [0, 0, 0])
    assert sum(data.xfrc_applied[i, 2] for i in ids) == pytest.approx(.257 * 9.81)


def test_arm_reaction_and_disable_reset(tmp_path):
    model, data, arm, step = moving_fixture("arm", tmp_path)
    arm.command([.4, 0, 0, 0])
    arm.apply(data, [0, 0, 0])
    data.xfrc_applied[:] = 0
    step.mj_step(model, data)
    assert data.qvel[model.jnt_dofadr[arm.joints[0]]] > 0
    assert data.qvel[5] < 0
    arm.command(enabled=False)
    arm.apply(data, [0, 0, 0])
    assert np.all(data.ctrl[arm.motors] == 0)
    arm.command(enabled=True)
    arm.apply(data, [0, 0, 0])
    assert abs(arm.target[0] - data.qpos[model.jnt_qposadr[arm.joints[0]]]) < 1e-10


def test_jaw_stall_force_and_rate():
    model, data, arm = fixture('gripper')
    for joint in arm.jaws:
        # The new bore and slot geometry maps this pose to a nominal 30 mm.
        data.qpos[model.jnt_qposadr[joint]] = .316
    arm.command(pwm=1100)
    arm.apply(data, [0, 0, 0])
    for _ in range(810):
        arm.apply(data, [0, 0, 0])
    # A 30 mm opening stalls against a target beyond the mechanical stop.
    assert data.ctrl[arm.jaw_motors[0]] == pytest.approx(-48.5, abs=.1)
    assert abs(data.ctrl[arm.jaw_motors[0]]) <= 48.5


def test_jaw_nominal_rate(tmp_path):
    model, data, arm, step = moving_fixture("gripper", tmp_path, gravity="0 0 0")
    # Isolate no-load motion. The free test sphere has no vehicle buoyancy
    # and would otherwise accelerate down through the water during this test.
    arm.command(pwm=1900)
    for _ in range(400):
        data.xfrc_applied[:] = 0
        arm.apply(data, [0, 0, 0])
        step.mj_step(model, data)
    # Half a nominal stroke in 0.8 s, allowing for servo lag.
    assert 30 < arm.state(data)['aperture_mm'] < 32


def test_external_contact_samples_limit_jaw_force():
    model, data, arm = fixture('arm')
    geom = next(iter(arm._finger))
    joint = arm.jaws[arm._finger[geom]]
    anchor = data.xanchor[joint].copy()
    arm.contact_samples = lambda: [(geom, -1, anchor + np.array([.001, 0., 0.]), np.array([0., 1., 0.]), 100.)]
    limits = arm._closing_limits(data)
    assert limits[arm._finger[geom]] < 48.5
    assert limits[1 - arm._finger[geom]] == 48.5


def test_partial_immersion_scales_link_loads():
    model, data, arm = fixture('arm')
    arm.apply(data, [0, 0, 0], surface_height=lambda position, stamp: position[2] - 1.)
    assert np.allclose(data.xfrc_applied[arm.bodies], 0.)
    data.xfrc_applied[:] = 0.
    arm.apply(data, [0, 0, 0], surface_height=lambda position, stamp: position[2])
    half = data.xfrc_applied[arm.bodies, 2].copy()
    data.xfrc_applied[:] = 0.
    arm.apply(data, [0, 0, 0], surface_height=lambda position, stamp: position[2] + 1.)
    full = data.xfrc_applied[arm.bodies, 2]
    np.testing.assert_allclose(half, full * .5)
    np.testing.assert_allclose(full, [-arm.buoyant_mass[b] * model.opt.gravity[2] for b in arm.bodies])
