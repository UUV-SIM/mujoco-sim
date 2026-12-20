import mujoco as mj
import pytest

from uuv_mujoco.subsea.scene import SceneConfig, build
from uuv_mujoco.subsea.viewer_maps import map_inventory, pool_missing_primitives


@pytest.mark.parametrize('world,prefix', [('reef', 'coral_'), ('wreck', 'debris_')])
def test_decorations_are_noncontact_but_echo_candidates(world, prefix):
    scene = build(SceneConfig(world=world, vehicle='standard', tool='none'))
    data = mj.MjData(scene.model)
    mj.mj_forward(scene.model, data)
    inventory = map_inventory(scene.model, data)
    parts = [g for g in inventory['geometries'] if g['name'].startswith(prefix)]
    assert parts and all(g['contact_masks'] == [0, 0] and g['echo_group_candidate'] for g in parts)
    assert inventory['echo']['tilt_deg'] == pytest.approx(20)


def test_pool_primitive_adapter_and_echo_angle():
    scene = build(SceneConfig(world='pool', vehicle='standard', tool='none'))
    data = mj.MjData(scene.model)
    mj.mj_forward(scene.model, data)
    result = map_inventory(scene.model, data)
    assert result['surface_z_m'] == 0
    assert result['echo']['tilt_deg'] == pytest.approx(5)
    assert len([g for g in pool_missing_primitives(scene.model, data) if g['name'].startswith('piling_target_')]) == 3


def test_pool_profiles_keep_their_measured_layout_separate():
    from uuv_mujoco.pilot import SCENE
    model = mj.MjModel.from_xml_path(str(SCENE))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    data.qpos[0] += .5
    mj.mj_forward(model, data)
    result = map_inventory(model, data)
    assert result['spawn_m'] == [-3.25, 0, -2]
    assert result['base_position_m'] == [-2.75, 0, -2]
    assert pool_missing_primitives(model, data) == []
    floor = next(g for g in result['geometries'] if g['name'] == 'pool_floor')
    assert floor['material'] == 'pool_tile'
    assert floor['size_m'] == [5., 2.5, .05]
    assert sum(g['visible'] for g in result['geometries']) == 5


def test_valve_and_noncontact_guide_geometry():
    from uuv_mujoco.subsea.viewer_maps import visual_meshes
    scene = build(SceneConfig(world='pipeline', tool='none', vehicle='standard'))
    model = scene.model
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    inventory = map_inventory(model, data)
    assert any(g['body'] != 'world' for g in inventory['geometries'])
    ids = [g['id'] for g in inventory['geometries'] if g['visible']]
    visuals = list(visual_meshes(model, data))
    assert ids == [item['id'] for item, _, _ in visuals]
    assert all(v.shape[1] == 3 and f.shape[1] == 3 for _, v, f in visuals)
