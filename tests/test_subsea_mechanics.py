"""Independent physical checks for the articulated subsea tool."""
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from uuv_mujoco.physics.newton_mujoco_step import NewtonMuJoCoStep
from uuv_mujoco.subsea.arm import Arm, add_arm


def model_fixture(kind='gripper', bar_x=None, gravity='0 0 0', *, detailed=False, scene=None):
    root = ET.fromstring(f'<mujoco><compiler angle="radian"/><option timestep=".0005" gravity="{gravity}" integrator="implicitfast"/><worldbody><body name="base_link"><freejoint/><geom type="sphere" size=".03" mass="20"/></body></worldbody><actuator/></mujoco>')
    world = root.find('worldbody')
    base = world.find('body')
    if bar_x is not None:
        # Newton imports welds before joint constraints. Keep the stand at the
        # world origin with an explicit identity pose in both models.
        ET.SubElement(ET.SubElement(root, "equality"), "weld", name="stand", body1="base_link",
                      relpose="0 0 0 1 0 0 0", solref=".001 1", solimp=".999 .9999 .00001")
    add_arm(root, base, kind)
    if detailed:
        from uuv_mujoco.subsea.hardware import asset_dir
        from uuv_mujoco.subsea.jaw_contact import apply_contacts

        ET.SubElement(root, "asset")
        apply_contacts(root, base, asset_dir() / "newton")
    if bar_x is not None:
        # Fixed load cell; reaction is integrated solver contact normal force.
        ET.SubElement(world, 'geom', name='load_cell', type='box', pos=f'{bar_x} -.092 -.077', size='.001 .015 .012', friction='0 0 0')
    xml = ET.tostring(root, encoding="unicode")
    if scene is not None:
        scene.write_text(xml)
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    return m, d, Arm(m, kind)


def test_tip_opening_independent_kinematics():
    m, d, arm = model_fixture()
    for j in arm.jaws:
        d.qpos[m.jnt_qposadr[j]] = m.jnt_range[j, 1]
    d.joint("newton_stroke").qpos[0] = .0135
    mj.mj_forward(m, d)
    # Check the slotted central pin in local coordinates on both CAD pivots.
    center = d.body("arm_piston").xpos + np.array([.235-.000130, 0, 0])
    for name in ("jaw_left", "jaw_right"):
        body = d.body(name)
        relative = body.xmat.reshape(3, 3).T @ (center-body.xpos)
        assert relative[0] == pytest.approx(-.000130, abs=.000001)
    assert arm.state(d)["aperture_mm"] == pytest.approx(62., abs=.001)


def test_floating_base_reaction_and_forward_kinematics(tmp_path):
    path = tmp_path / "arm.xml"
    m, d, arm = model_fixture("arm", scene=path)
    step = NewtonMuJoCoStep(mj, m, path, composed=True)
    arm.contact_data = step.contact_data
    mj.mj_forward(m, d)
    assert d.site('tool_tip').xpos == pytest.approx([.20+.30+.235+.050, 0, -.105])
    arm.command([.4, 0, 0, 0])
    arm.apply(d, [0, 0, 0])
    d.xfrc_applied[:] = 0
    step.mj_step(m, d)
    assert d.qvel[m.jnt_dofadr[arm.joints[0]]] > 0
    assert d.qvel[5] < 0
    mj.mj_forward(m, d)
    mj.mj_subtreeVel(m, d)
    assert np.linalg.norm(d.subtree_angmom[m.body('base_link').id]) < 2e-6


def test_drag_dissipates_and_buoyancy_matches_gravity():
    m, d, arm = model_fixture('arm', gravity='0 0 -9.81')
    d.qvel[:6] = [1., -.5, .3, .4, -.2, .1]
    mj.mj_forward(m, d)
    arm.apply(d, [0, 0, 0])
    power = 0.
    for body in arm.bodies:
        vel = np.zeros(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, body, vel, 0)
        drag = d.xfrc_applied[body, :3] + arm.buoyant_mass[body]*m.opt.gravity
        power += drag @ vel[3:] + d.xfrc_applied[body, 3:] @ vel[:3]
    assert power <= 1e-12
    d.qvel[:] = 0
    mj.mj_forward(m, d)
    d.xfrc_applied[:] = 0
    arm.apply(d, [0, 0, 0])
    for body in arm.bodies:
        assert d.xfrc_applied[body, :3] == pytest.approx(-arm.buoyant_mass[body]*m.opt.gravity)


def load_cell_force(bar_x, tmp_path, *, detailed=False):
    path = tmp_path / "cell.xml"
    m, d, arm = model_fixture(bar_x=bar_x, detailed=detailed, scene=path)
    step = NewtonMuJoCoStep(mj, m, path, composed=True)
    arm.contact_data = step.contact_data
    for joint in arm.jaws:
        d.qpos[m.jnt_qposadr[joint]] = m.jnt_range[joint, 1]
    d.joint("newton_stroke").qpos[0] = .0135
    mj.mj_forward(m, d)
    arm.command(pwm=1100)
    for _ in range(6000):
        d.xfrc_applied[:] = 0
        arm.apply(d, [0, 0, 0])
        step.mj_step(m, d)
    force = 0.
    wrench = np.zeros(6)
    geom = m.geom('load_cell').id
    for i, contact in enumerate(step.contact_data.contact):
        if geom in (contact.geom1, contact.geom2):
            mj.mj_contactForce(m, step.contact_data, i, wrench)
            force += wrench[0]
    return force


@pytest.mark.parametrize('axial,expected', [(.067, 97.), (.045, 124.)])
def test_grip_load_cell_combined_normal(axial, expected, tmp_path):
    force = load_cell_force(.034 + .235 + axial, tmp_path)
    assert force == pytest.approx(expected, rel=.15)

@pytest.mark.parametrize('axial,expected', [(.067, 97.), (.045, 124.)])
def test_sectioned_cad_grip_load_cell(axial, expected, tmp_path):
    from uuv_mujoco.subsea.hardware import asset_dir

    if not (asset_dir() / 'catalogue.json').is_file():
        pytest.skip("Requires locally prepared manufacturer CAD")
    force = load_cell_force(.034 + .235 + axial, tmp_path, detailed=True)
    assert force == pytest.approx(expected, rel=.15)
