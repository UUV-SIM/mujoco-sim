"""Compare device link loads with the CPU model under matched states."""
import mujoco as mj
import numpy as np
import pytest
import warp as wp

from physics.warp_arm import link_loads
from uuv_mujoco.subsea.arm import Arm
from uuv_mujoco.subsea.scene import SceneConfig, build


def test_link_loads_match_cpu_at_surface():
    model = build(SceneConfig(vehicle='standard', tool='arm', cad=False, sonar=False)).model
    data = mj.MjData(model)
    data.qpos[2] = 0.
    data.qvel[:6] = [.12, -.07, .03, .04, -.03, .02]
    mj.mj_forward(model, data)
    arm = Arm(model, 'arm')
    current = np.array([.02, -.01, 0.])
    arm.apply(data, current, surface_height=lambda pos, stamp: 0.)
    ids = arm.bodies
    poses, twists = [], []
    for i in ids:
        poses.append([*data.xpos[i], *data.xquat[i, 1:], data.xquat[i, 0]])
        velocity = np.zeros(6)
        mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, i, velocity, 0)
        twists.append([*velocity[3:], *velocity[:3]])
    device = 'cpu'
    def arr(values, dtype):
        return wp.array(np.asarray(values), dtype=dtype, device=device)
    out = wp.zeros(len(ids), dtype=wp.spatial_vector, device=device)
    wp.launch(link_loads, dim=(1, len(ids)), device=device, inputs=[
        arr([list(range(len(ids)))], int), arr(poses, wp.transform), arr(twists, wp.spatial_vector), out,
        arr(model.body_ipos[ids], wp.vec3), arr([arm.drag_gain[i] for i in ids], wp.vec3),
        arr([arm.buoyant_mass[i] for i in ids], float), arr([arm.immersion_radius[i] for i in ids], float),
        arr([current], wp.vec3), wp.vec3(*model.opt.gravity), 0.])
    np.testing.assert_allclose(out.numpy(), data.xfrc_applied[ids], atol=2e-5, rtol=2e-5)


def test_joint_controls_are_isolated_between_worlds():
    from physics.warp_arm import joint_controls

    q = wp.array([[0., 0.], [0., 0.]], dtype=float, device='cpu')
    v = wp.array([[0., 0.], [0., 0.]], dtype=float, device='cpu')
    target = wp.array([[.1, -.1], [.2, .2]], dtype=float, device='cpu')
    out = wp.full(10, value=17., dtype=float, device='cpu')
    wp.launch(joint_controls, dim=(2, 2), device='cpu', inputs=[q, v,
        wp.array([0, 1], dtype=int, device='cpu'), wp.array([0, 1], dtype=int, device='cpu'),
        wp.array([1, 3], dtype=int, device='cpu'), target,
        wp.array([1, 0], dtype=int, device='cpu'), 5, out])
    np.testing.assert_allclose(out.numpy(), [17, 3, 17, -3, 17, 17, 0, 17, 0, 17])


def test_batched_arm_controller_matches_cpu_and_resets_one_world():
    from types import SimpleNamespace
    import mujoco_warp as mjw
    from physics.warp_arm import WarpArm

    model = build(SceneConfig(vehicle='standard', tool='arm', cad=False, sonar=False)).model
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    count = 2
    with wp.ScopedDevice('cpu'):
        mm = mjw.put_model(model, batch_sizes={k: count for k in ('jnt_stiffness', 'qpos_spring', 'dof_damping')})
        md = mjw.make_data(model, nworld=count, nconmax=32, njmax=256)
    q = np.tile(data.qpos, count).astype(np.float32)
    for w in range(count):
        start = w * model.nq
        q[start + 3:start + 7] = [0., 0., 0., 1.]
    state = SimpleNamespace(joint_q=wp.array(q, dtype=float, device='cpu'),
        joint_qd=wp.zeros(count * model.nv, dtype=float, device='cpu'),
        body_q=wp.array(np.tile(np.r_[np.zeros(3), [0, 0, 0, 1]], (count*(model.nbody-1), 1)), dtype=wp.transform, device='cpu'),
        body_qd=wp.zeros(count*(model.nbody-1), dtype=wp.spatial_vector, device='cpu'),
        body_f=wp.zeros(count*(model.nbody-1), dtype=wp.spatial_vector, device='cpu'))
    control = wp.zeros(count*model.nu, dtype=float, device='cpu')
    plant = SimpleNamespace(model=model, worlds=count, dt=model.opt.timestep, device=wp.get_device('cpu'),
        ids=np.arange(count)*(model.nbody-1), solver=SimpleNamespace(mjw_model=mm), data=md,
        control=SimpleNamespace(mujoco=SimpleNamespace(ctrl=control)),
        hull=SimpleNamespace(currents=wp.zeros(count, dtype=wp.vec3, device='cpu'), surface=0.))
    arm = WarpArm(plant)
    angles = [.1, -.2, .3, -.4]
    arm.command(0, angles, pwm=1900)
    arm.command(1, [-v for v in angles], pwm=1100)
    arm.launch(state)
    cpu = Arm(model, 'arm')
    cpu.command(angles, pwm=1900)
    cpu.apply(data, [0, 0, 0])
    actual = control.numpy().reshape(count, model.nu)
    np.testing.assert_allclose(actual[0, cpu.motors + cpu.jaw_motors], data.ctrl[cpu.motors + cpu.jaw_motors], atol=1e-5)
    # One world has a hard jaw contact. Its normal force limits the jaw
    # command while the other world remains independent.
    jaw = cpu.jaws[0]
    geom = next(g for g, side in cpu._finger.items() if side == 0)
    q = state.joint_q.numpy()
    q[model.nq + model.jnt_qposadr[jaw]] = .5
    state.joint_q.assign(q)
    md.nacon.assign(np.array([1], dtype=np.int32))
    def patch(array, index, value):
        values = array.numpy()
        values[index] = value
        array.assign(values)
    patch(md.contact.worldid, 0, 1)
    patch(md.contact.geom, 0, [geom, 0])
    patch(md.contact.dim, 0, 1)
    patch(md.contact.efc_address, (0, 0), 0)
    patch(md.efc.force, (1, 0), 100.)
    patch(md.contact.frame, 0, np.eye(3))
    patch(md.contact.pos, 0, [.001, 0., 0.])
    patch(md.xanchor, (1, jaw), [0., 0., 0.])
    patch(md.xaxis, (1, jaw), [0., 0., 1.])
    targets = arm.jaw_targets.numpy()
    targets[1, 0] = -.01
    arm.jaw_targets.assign(targets)
    arm.launch(state)
    actual = control.numpy().reshape(count, model.nu)
    assert actual[1, cpu.jaw_motors[0]] == pytest.approx(-62. * .005 / .067, abs=1e-5)
    assert actual[0, cpu.jaw_motors[0]] > -1.
    arm.reset(0)
    arm.launch(state)
    actual = control.numpy().reshape(count, model.nu)
    np.testing.assert_allclose(actual[0, cpu.motors + cpu.jaw_motors], 0.)
    assert np.any(actual[1, cpu.motors] != 0.)
    assert np.all(mm.jnt_stiffness.numpy()[0, cpu.joints] == 90.)
    assert np.all(mm.jnt_stiffness.numpy()[1, cpu.joints] == 0.)
