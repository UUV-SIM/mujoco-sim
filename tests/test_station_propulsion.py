import numpy as np
import pytest

from uuv_mujoco.station_propulsion import mapping, profile, spin_signs
from uuv_mujoco.station_setup import Setup
from uuv_mujoco.subsea.plant import Plant
from uuv_mujoco.subsea.scene import SceneConfig


def test_heavy_channels_have_expected_single_motor_wrenches():
    setup = Setup(vehicle="heavy")
    horizontal, vertical, channels, signs = mapping(setup)
    plant = Plant(SceneConfig(vehicle="heavy", tool="none", cad=False, sonar=False))
    assert channels == plant.channels
    assert len(horizontal) == 4 and len(vertical) == 4 and signs == (1,) * 8
    w = plant.allocation
    assert np.linalg.matrix_rank(w) == 6
    assert np.all(w[2, 4:] < 0)
    assert np.array_equal(np.sign(w[3, 4:]), [1, -1, 1, -1])
    assert np.array_equal(np.sign(w[4, 4:]), [1, 1, -1, -1])


def test_hull_profiles_reject_standard_calibrated_properties():
    hull = Plant(SceneConfig(vehicle="heavy", tool="none", cad=False, sonar=False)).scene.hull
    for forbidden in ({"cad_body": {}}, {"hydrodynamic_matrices": {"active": True}},
                      {"fossen_residual": {"active": True}}):
        with pytest.raises(ValueError, match="Standard-only"):
            profile(Setup(vehicle="heavy"), forbidden, hull)
    assert len(mapping(Setup(vehicle="scout"))[2]) == 3
    assert len(spin_signs(Setup(vehicle="heavy"))) == 8


@pytest.mark.parametrize('vehicle', ['standard', 'heavy', 'scout'])
def test_single_motor_force_uses_compiled_site_actuator(vehicle):
    import mujoco as mj

    plant = Plant(SceneConfig(vehicle=vehicle, tool='none', cad=False, sonar=False))
    model, data = plant.model, plant.data
    data.qpos[3:7] = (1, 0, 0, 0)
    for channel, actuator in enumerate(plant.indices):
        data.ctrl[:] = 0.
        data.ctrl[actuator] = 1.
        mj.mj_forward(model, data)
        wrench = data.qfrc_actuator[:6].copy()
        # Free-joint generalized torque is about the body origin. The allocator
        # uses torque about the body center of mass.
        wrench[3:] -= np.cross(model.body_ipos[plant.base], wrench[:3])
        np.testing.assert_allclose(wrench, plant.allocation[:, channel], atol=1e-10)
