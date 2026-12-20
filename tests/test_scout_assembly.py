"""Scout bore and historic assembly compatibility."""
import numpy as np
import pytest
from uuv_mujoco.subsea.plant import Plant
from uuv_mujoco.subsea.scene import SceneConfig


def test_scout_bore_and_mass():
    plant = Plant(SceneConfig(vehicle='scout', tool='none', cad=False))
    model = plant.model
    assert model.body('base_link').mass[0] == pytest.approx(52)
    assert model.site('cob_site').id >= 0
    assert model.site('base_link_origin_site').id >= 0
    assert model.geom('scout_hull_-1').id >= 0
    assert model.geom('scout_hull_1').id >= 0
    assert plant.data.ncon == 0
    plant.step(100)
    assert np.isfinite(plant.data.qpos).all()


def test_propeller_sweeps_clear_hull_and_supports():
    p = Plant(SceneConfig(vehicle="scout", tool="none", cad=False, sonar=False))
    m, d = p.model, p.data
    for name, axis in (("dive", [0, 0, 1]), ("port", [1, 0, 0]), ("starboard", [1, 0, 0])):
        duct = m.body("scout_duct_" + name).id
        site = m.site("thr_" + name).id
        np.testing.assert_allclose(d.xpos[duct], d.site_xpos[site], atol=1.e-8)
        np.testing.assert_allclose(d.xmat[duct].reshape(3, 3)[:, 2], axis, atol=1.e-8)
        # Outermost capsule endpoint plus its radius gives a swept disc.
        radius = 0.
        for i in range(3):
            blade = m.geom(f"scout_{name}_blade_{i}").id
            direction = d.geom_xmat[blade].reshape(3, 3)[:, 2]
            for sign in (-1, 1):
                offset = d.geom_xpos[blade] + sign * direction * m.geom_size[blade, 1] - d.xpos[duct]
                radius = max(radius, np.linalg.norm(offset) + m.geom_size[blade, 0])
        if name == "dive":
            for end in ("scout_hull_1", "scout_hull_-1"):
                cap = m.geom(end)
                assert abs(cap.pos[0]) - cap.size.sum() > radius
            for side in (-1, 1):
                for prefix in ("scout_bore_side", "bore_strut"):
                    wall = m.geom(f"{prefix}_{side}")
                    assert abs(wall.pos[1]) - wall.size[1] > radius
        else:
            assert abs(m.site(site).pos[1]) - radius > m.geom("outrigger").size[1]


@pytest.mark.parametrize("vehicle", ["standard", "heavy", "scout"])
def test_payload_mounts_seat_on_hull_and_clear_propellers(vehicle):
    cfg = SceneConfig(vehicle=vehicle, tool="none", sonar=False, world="pool", cad=False,
                      live_instruments=True, ping360=True, dvl=True)
    m = Plant(cfg).model
    for key, sign in (("dvl", -1), ("ping360", 1)):
        housing = m.geom("live_" + key + "_housing")
        foot, post, flange = (m.geom(key + "_" + name) for name in ("foot", "post", "flange"))
        np.testing.assert_allclose(m.site(key + "_site").pos, housing.pos)
        assert sign*post.pos[2] - post.size[1] == pytest.approx(sign*foot.pos[2] + foot.size[2])
        assert sign*flange.pos[2] + flange.size[1] == pytest.approx(sign*housing.pos[2] - housing.size[1])
        assert sign*post.pos[2] + post.size[1] == pytest.approx(sign*housing.pos[2] - housing.size[1])
        if vehicle == "scout":
            assert abs(housing.pos[0]) - housing.size[0] > .060
            assert sign*foot.pos[2] - foot.size[2] < .115 < sign*foot.pos[2] + foot.size[2]


def test_scout_nose_joint_is_hidden_under_the_collar():
    model = Plant(SceneConfig(vehicle="scout", tool="none", cad=False)).model
    cap, band = model.geom("nose_port"), model.geom("section_5")
    aft, forward = band.pos[0] + np.array([-1., 1.]) * band.size[1]
    assert cap.size[0] < band.size[0]
    assert np.sqrt(cap.size[0]**2 - (cap.pos[0] - aft)**2) < .115
    assert np.sqrt(cap.size[0]**2 - (cap.pos[0] - forward)**2) > .115


def test_scout_mount_revision_moves_only_instrument_sites():
    from uuv_mujoco.subsea.scene import build

    old, new = (build(SceneConfig(vehicle="scout", tool="none", sonar=False, cad=False, hardware=False,
                                  mount_layout=v, live_instruments=True, ping360=True)).model for v in (0, 1))
    for field in ("site_quat", "body_pos", "body_mass", "body_inertia", "actuator_gear"):
        np.testing.assert_array_equal(getattr(old, field), getattr(new, field))
    expected = old.site_pos.copy()
    np.testing.assert_array_equal(old.site("dvl_site").pos, [.24, 0., -.133])
    np.testing.assert_array_equal(old.site("ping360_site").pos, [.24, 0., .141])
    expected[old.site("dvl_site").id] = [.24, 0., -.143]
    expected[old.site("ping360_site").id] = [-.24, 0., .157]
    np.testing.assert_array_equal(new.site_pos, expected)
