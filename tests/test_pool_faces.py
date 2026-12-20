import mujoco as mj
import numpy as np
import pytest

from uuv_mujoco.subsea.pool_faces import pool_from_model
from uuv_mujoco.subsea.scene import SceneConfig, build


def test_research_pool():
    m = mj.MjModel.from_xml_path('uuv_mujoco/scenes/bluerov2_research_pool_scene.xml')
    pool = pool_from_model(m)
    assert (pool.x0, pool.x1, pool.y0, pool.y1, pool.bottom, pool.top) == pytest.approx((-5, 5, -2.5, 2.5, -5, 0))
    assert [f.side for f in pool.faces] == ['floor', '-x', '+x', '-y', '+y']
    m.geom_quat[m.geom('pool_wall_px').id] = [np.cos(.1), 0, 0, np.sin(.1)]
    assert pool_from_model(m) is None


@pytest.mark.parametrize('vehicle', ['standard', 'heavy', 'scout'])
def test_composed_pool(vehicle):
    model = build(SceneConfig(vehicle=vehicle, world='pool', tool='none')).model
    pool = pool_from_model(model)
    assert (pool.x0, pool.x1, pool.y0, pool.y1, pool.bottom, pool.top) == pytest.approx((-4.95, 4.95, -2.95, 2.95, -5, 0))
    model.geom_bodyid[pool.faces[1].geom_id] = 1
    assert pool_from_model(model) is None


def test_nonpool_and_floor_only():
    assert pool_from_model(build(SceneConfig(world='pipeline')).model) is None
    model = mj.MjModel.from_xml_string('<mujoco><worldbody><geom name="pool_floor" type="box" size="5 2.5 .05" pos="0 0 -5.05"/></worldbody></mujoco>')
    assert pool_from_model(model) is None
