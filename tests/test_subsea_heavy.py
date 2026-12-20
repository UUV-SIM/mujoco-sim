"""Heavy geometry, control authority and static CPU integration checks."""
import numpy as np
import pytest

from uuv_mujoco.subsea.plant import Plant
from uuv_mujoco.subsea.scene import SceneConfig


@pytest.mark.parametrize('cad', [False, True])
def test_heavy_geometry_and_allocation(cad):
    plant = Plant(SceneConfig(vehicle='heavy', tool='none', cad=cad))
    model = plant.model
    for side, y in (('r', -.218), ('l', .218)):
        for end, x in (('f', .120), ('r', -.120)):
            key = f'ver_{side}{end}'
            site = model.site('thr_' + key)
            np.testing.assert_allclose(site.pos, [x, y, .079])
            motor = model.actuator(key)
            np.testing.assert_allclose(motor.gear[:3], [0, 0, -1])
            if plant.config.hardware:
                sign = 1 if y > 0 else -1
                assert model.geom(f'heavy_cad_t200_{sign}_{x}').id >= 0
            else:
                assert model.geom(f'{key}_rim_0_0.052').id >= 0
                assert model.geom(f'{key}_hub').id >= 0
    assert np.linalg.matrix_rank(plant.allocation) == 6
    for sign in (-1, 1):
        guard = model.geom(f'heavy_guard_{sign}_0.12')
        assert abs(guard.pos[1]) + guard.size[1] == pytest.approx(.287)
        assert guard.contype[0] != 0
    assert plant.data.ncon == 0
    plant.step(100)
    assert np.isfinite(plant.data.qpos).all()
    assert np.isfinite(plant.data.qvel).all()


def test_guard_excludes_the_rotor_discs():
    p = Plant(SceneConfig(vehicle="heavy", tool="none", cad=False, sonar=False))
    model, data = p.model, p.data
    for key in ("ver_rf", "ver_lf", "ver_rr", "ver_lr"):
        centre = data.site("thr_" + key).xpos
        for i in range(model.ngeom):
            geom = model.geom(i)
            if not geom.name.startswith("heavy_guard_"):
                continue
            offset = data.geom_xmat[i].reshape(3, 3).T @ (centre - data.geom_xpos[i])
            distance = np.linalg.norm(np.maximum(abs(offset[:2])-geom.size[:2], 0.))
            assert distance > .048, (key, geom.name, distance)
