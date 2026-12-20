"""Sample the conservative arm command boundary against compiled collision shapes."""
import itertools
import mujoco
import numpy as np
import pytest
from uuv_mujoco.subsea.arm import Arm
from uuv_mujoco.subsea.arm_envelope import safe_target
from uuv_mujoco.subsea.scene import SceneConfig, build


def test_invalid_and_forbidden_targets():
    assert not safe_target([0, -1., -1.4, 0])
    assert not safe_target([0, float('nan'), 0, 0])
    assert not safe_target([0, 0])
    assert safe_target([0, -1., -1., 0])


@pytest.mark.parametrize('vehicle', ['standard', 'heavy'])
def test_sampled_boundary_does_not_contact_hull(vehicle):
    model = build(SceneConfig(vehicle=vehicle, tool='arm', world='pool', cad=False, sonar=False)).model
    data = mujoco.MjData(model)
    arm = Arm(model, 'arm')
    # Focus on both sides of the proposed boundary. Yaw and roll include stops.
    for yaw, pitch, elbow, roll in itertools.product((-1.2, 0., 1.2), np.linspace(-1, -.6, 9), np.linspace(-1.4, -.9, 11), (-3., 0., 3.)):
        target = (yaw, pitch, elbow, roll)
        if not safe_target(target):
            continue
        for joint, value in zip(arm.joints, target):
            data.qpos[model.jnt_qposadr[joint]] = value
        mujoco.mj_forward(model, data)
        for contact in data.contact:
            names = (model.geom(contact.geom1).name, model.geom(contact.geom2).name)
            assert not (any(n.startswith(('arm_', 'jaw_')) for n in names)
                        and any(n.startswith('electronics_enclosure') for n in names)), (target, names)


@pytest.mark.parametrize("vehicle", ["standard", "heavy"])
def test_moving_links_retain_hull_collisions(vehicle):
    model = build(SceneConfig(vehicle=vehicle, tool='arm', world='pool', cad=False, sonar=False)).model
    data = mujoco.MjData(model)
    arm = Arm(model, 'arm')
    # Include every moving body and self contact, even outside the end effector.
    root = model.body_rootid[model.body("arm_mount").id]
    def contacts(target):
        data.qpos[model.jnt_qposadr[arm.joints]] = target
        mujoco.mj_forward(model, data)
        return [(model.geom(c.geom1).name, model.geom(c.geom2).name) for c in data.contact
                if all(model.body_rootid[model.geom_bodyid[g]] == root for g in (c.geom1, c.geom2))]

    assert contacts((0, -1, -1.4, 0)), "Folded tool should contact the enclosure"
    for name in ("shoulder", "elbow", "roll"):
        link = model.body("arm_" + name).id
        assert ((root << 16) + link) not in model.exclude_signature
    for target in itertools.product((-1.2, 0., 1.2), np.linspace(-1, 1, 9),
                                    np.linspace(-1.4, 1.4, 29), (-3., 0., 3.)):
        if safe_target(target):
            assert not contacts(target), target


def test_visual_fittings_follow_their_link_without_changing_dynamics():
    old, new = (build(SceneConfig(cad=False, assembly_version=v)).model for v in (2, 3))
    for key in ("body_mass", "body_inertia", "body_ipos", "jnt_axis", "jnt_range", "actuator_gear"):
        np.testing.assert_array_equal(getattr(old, key), getattr(new, key))
    for name in ("yaw", "shoulder", "elbow"):
        part = new.geom("arm_" + name + "_cheek_1")
        assert part.bodyid[0] == new.body("arm_" + name).id
        assert part.contype[0] == part.conaffinity[0] == 0


def test_commands_stop_short_of_the_hull():
    model = build(SceneConfig(tool="arm", cad=False)).model
    arm = Arm(model, "arm")
    arm.command([0., -1., -1.4, 0.])
    assert arm.target.tolist() == pytest.approx([0., -1., -1., 0.])
    arm.command([0., -.5, -1.4, 0.])
    assert arm.target.tolist() == pytest.approx([0., -.5, -1.4, 0.])


def test_vendor_registration_and_contact_geometry():
    from uuv_mujoco.subsea.geometry import surface_mesh
    from uuv_mujoco.subsea.hardware import asset_dir
    if not (asset_dir() / "catalogue.json").is_file():
        pytest.skip("Requires prepared vendor geometry")
    model = build(SceneConfig(vehicle="heavy", tool="arm", hardware=True, precise_jaws=True)).model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def points(name):
        i = model.geom(name).id
        vertices, _ = surface_mesh(model, i, compact=False)
        return (vertices @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i]
                - data.xpos[model.body("base_link").id])

    for sign in (-1, 1):
        guard = points(f"heavy_cad_guard_{sign}")
        np.testing.assert_allclose(np.ptp(guard, axis=0), [.43445, .1184, .0127], atol=.00015)
        assert np.max(sign * guard[:, 1]) == pytest.approx(.287, abs=.0005)
        foam = points(f"heavy_cad_foam_{sign}")
        cover = points(f"heavy_cad_fairing_{sign}")
        assert cover[:, 2].max() > foam[:, 2].max()
        assert np.all(sign * foam[:, 1] > 0)
        for x in (-.12, .12):
            duct = points(f"heavy_cad_t200_{sign}_{x}")
            centre = (duct.min(0) + duct.max(0)) / 2
            np.testing.assert_allclose(centre[:2], [x, sign * .218], atol=.003)
        pad = points(f"arm_mount_pad_{sign}")
        shoe = points(f"arm_mount_shoe_{sign}")
        assert pad[:, 2].min() == pytest.approx(shoe[:, 2].max())
        assert pad[:, 2].max() == pytest.approx(-.113)
    for side in ("left", "right"):
        jaw = model.body("jaw_" + side).id
        assert model.geom("newton_" + side).bodyid[0] == jaw
        assert sum((model.geom_bodyid == jaw) & (model.geom_contype != 0)) > 10
    for key, radius in (("output", .016), ("clamp", .021)):
        local = points("arm_roll_" + key) - (data.xpos[model.body("arm_roll").id] - data.xpos[1])
        assert np.linalg.norm(local[:, 1:], axis=1).min() == pytest.approx(radius, abs=2e-6)


@pytest.mark.parametrize("vehicle,tool", [("standard", "arm"), ("heavy", "arm"), ("scout", "none")])
def test_visual_revision_preserves_mounts_and_waterline_envelopes(vehicle, tool):
    before, after = [build(SceneConfig(vehicle=vehicle, tool=tool, cad=False, hardware=False,
                                       assembly_version=v, mount_layout=0)).model for v in (2, 3)]
    for name in ("site_pos", "site_quat", "body_pos", "body_mass", "body_inertia", "actuator_gear"):
        np.testing.assert_array_equal(getattr(before, name), getattr(after, name))
    assert Arm(after, tool).immersion_radius == pytest.approx(Arm(before, tool).immersion_radius)
