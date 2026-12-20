"""Static, CPU-only checks for the procedural inspection environments."""
import itertools
import xml.etree.ElementTree as ET

import mujoco
import pytest

from uuv_mujoco.subsea.biomes import add_biome


@pytest.mark.parametrize('name', ['farm', 'harbor', 'wind', 'wreck', 'reef', 'cave'])
@pytest.mark.parametrize('seed', [0, 1, 42, 99])
def test_biome_is_deterministic_and_corridor_clear(name, seed):
    def build():
        root = ET.Element('mujoco')
        world = ET.SubElement(root, 'worldbody')
        add_biome(world, name, seed)
        return root, world

    root, world = build()
    assert ET.tostring(root) == ET.tostring(build()[0])
    assert len(world.findall("site[@name='mission_goal']")) == 1
    geoms = world.findall('geom')
    assert len(geoms) < 550
    assert len({g.get('name') for g in geoms}) == len(geoms)
    assert all(g.get('group') != '5' for g in geoms)
    for geom in geoms:
        coords = list(map(float, (geom.get('pos') or geom.get('fromto')).split()))
        for i in range(0, len(coords), 3):
            assert -4 <= coords[i] <= 28
            assert -9 <= coords[i+1] <= 9
            assert -5 <= coords[i+2] <= 0
    body = ET.SubElement(world, 'body', pos='0 0 -3.2')
    ET.SubElement(body, 'freejoint')
    ET.SubElement(body, 'geom', type='sphere', size='.75', mass='1')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    for x in range(21):
        data.qpos[:3] = (x, 0, -3.2)
        mujoco.mj_forward(model, data)
        assert data.ncon == 0, (name, seed, x)


def test_unknown_biome_rejected():
    with pytest.raises(ValueError):
        add_biome(ET.Element('worldbody'), 'unknown', 0)


@pytest.mark.parametrize(('name', 'landmarks'), [
    ('farm', ('net_diagonal_', 'float_')),
    ('harbor', ('pier_', 'fender_', 'guide_light_')),
    ('wind', ('tower_sleeve_', 'footing_', 'bolted_crossbar_')),
    ('wreck', ('wreck_hull_', 'deckhouse_post_', 'mast_', 'rigging_', 'salvage_')),
    ('reef', ('rock_', 'coral_fan_')),
    ('cave', ('vault_arch_', 'hanging_formation_', 'ceiling_crack_')),
])
def test_seed_changes_scene_and_landmarks_exist(name, landmarks):
    worlds = []
    for seed in (7, 99):
        world = ET.Element('worldbody')
        add_biome(world, name, seed)
        worlds.append(world)
        names = [geom.get('name') for geom in world.findall('geom')]
        assert all(any(n.startswith(prefix) for n in names) for prefix in landmarks)
        assert len(names) < 550
    assert ET.tostring(worlds[0]) != ET.tostring(worlds[1])


@pytest.mark.parametrize(('name', 'site'), [
    ('farm', 'net_transect'), ('harbor', 'docking_mouth'),
    ('wind', 'brace_crosspoint'), ('wreck', 'salvage_target'),
    ('reef', 'reef_transect'), ('cave', 'cave_return'),
])
def test_task_site_and_scout_clearance(name, site):
    root = ET.Element('mujoco')
    world = ET.SubElement(root, 'worldbody')
    add_biome(world, name, 13)
    assert world.find(f"site[@name='{site}']").get('rgba') == '0 0 0 0'
    body = ET.SubElement(world, 'body', pos='0 0 -3.2')
    ET.SubElement(body, 'freejoint')
    ET.SubElement(body, 'geom', type='box', size='.8 .115 .115', mass='1')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    for x in range(21):
        data.qpos[:3] = (x, 0, -3.2)
        mujoco.mj_forward(model, data)
        assert data.ncon == 0


def test_farm_net_curvature_is_seeded_and_continuous():
    curves = []
    for seed in (0, 1):
        world = ET.Element('worldbody')
        add_biome(world, 'farm', seed)
        panels = [g for g in world.findall('geom') if g.get('name').startswith('net_j_')]
        assert len(panels) == 22
        y = [float(g.get('pos').split()[1]) for g in panels]
        assert all(abs(v - 1.5) <= .12 for v in y)
        assert max(abs(a-b) for a, b in itertools.pairwise(y)) < .03
        curves.append(y)
    assert curves[0] != curves[1]
