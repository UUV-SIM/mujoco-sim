import xml.etree.ElementTree as ET
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from uuv_mujoco.bridge.dvl_a50_sensor_model import beam_directions_frd
from uuv_mujoco.bridge.ros2_dvl_beam_geometry import (
    beam_returns,
    bottom_track,
    prepare_beams,
    dvl_beam_geometry_from_mujoco,
)


def make_scene(blocked=(), kind='self', floor=True, z=-1):
    root = ET.fromstring('<mujoco><worldbody><body name="base_link" pos="0 0 -1"><freejoint/><geom type="sphere" size=".05"/><site name="dvl_site" quat="0 1 0 0"/></body></worldbody></mujoco>')
    world = root.find('worldbody')
    base = world.find('body')
    base.set('pos', f'0 0 {z}')
    if floor:
        ET.SubElement(world, 'geom', type='plane', pos='0 0 -3', size='5 5 .1')
    for i in blocked:
        ray = np.array(beam_directions_frd()[i]) * [1, -1, -1]
        offset = ray * .6
        if kind == 'self':
            parent = ET.SubElement(base, 'body', pos=' '.join(map(str, offset)))
            ET.SubElement(parent, 'joint', type='hinge', axis='1 0 0')
        else:
            parent = ET.SubElement(world, 'body', pos=' '.join(map(str, offset + [0, 0, z])))
            if kind == 'moving':
                ET.SubElement(parent, 'freejoint')
        ET.SubElement(parent, 'geom', type='sphere', size='.06', mass='.1')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


@pytest.mark.parametrize('count', [0, 1, 2, 4])
def test_self_first_hit(count):
    model, data = make_scene(range(count))
    ranges, incidence, reasons = bottom_track(model, data)
    assert reasons.count('self') == count
    assert reasons.count('ok') == 4 - count
    for distance, angle, reason in zip(ranges, incidence, reasons):
        assert (distance is None) == (reason == 'self')
        if reason == 'self':
            assert angle == 0


@pytest.mark.parametrize('kind,expected', [('moving', 'moving'), ('static', 'ok')])
def test_other_body(kind, expected):
    model, data = make_scene([0], kind)
    ranges, _, reasons = bottom_track(model, data)
    assert reasons[0] == expected
    if kind == 'static':
        assert ranges[0] < 1
    else:
        assert ranges[0] is None


def test_no_return_and_dry():
    model, data = make_scene(floor=False)
    assert bottom_track(model, data)[2] == ('no_return',) * 4
    model, data = make_scene(z=0)
    assert bottom_track(model, data)[2] == ('dry',) * 4


@pytest.mark.parametrize("kind", ("self", "moving", "static"))
def test_stock_bridge_keeps_its_original_raw_return_and_filters_tracking(kind):
    model, data = make_scene([0], kind)
    bridge = SimpleNamespace(model=model, _base_id=model.body('base_link').id,
        _dvl_site_id=model.site('dvl_site').id,
        _dvl_sensor_model=SimpleNamespace(directions_frd=beam_directions_frd()))
    ranges, incidence = dvl_beam_geometry_from_mujoco(bridge, data)
    floor = [2. / abs(direction[2]) for direction in beam_directions_frd()[1:]]
    raw = beam_returns(prepare_beams(bridge, data))
    assert raw.ranges == pytest.approx([.54, *floor])
    assert raw.incidence[0] == pytest.approx(1.)
    mission_ranges, cosine, reasons = bottom_track(model, data)
    assert (ranges, incidence) == (mission_ranges, cosine)
    if kind == "static":
        assert mission_ranges == pytest.approx(ranges) and reasons[0] == "ok"
    else:
        assert mission_ranges[0] is None and reasons[0] == kind


@pytest.mark.parametrize('moving,reason', [(False, 'ok'), (True, 'moving')])
def test_nested_geom_inherits_parent_motion(moving, reason):
    ray = np.array(beam_directions_frd()[0]) * [1, -1, -1]
    pos = ray * .6 + [0, 0, -1]
    root = ET.fromstring('<mujoco><worldbody><body name="base_link" pos="0 0 -1"><freejoint/><geom size=".05"/><site name="dvl_site" quat="0 1 0 0"/></body></worldbody></mujoco>')
    world = root.find('worldbody')
    outer = ET.SubElement(world, 'body', pos=' '.join(map(str, pos)))
    if moving:
        ET.SubElement(outer, 'freejoint')
    inner = ET.SubElement(outer, 'body')
    ET.SubElement(inner, 'geom', type='sphere', size='.06', mass='.1')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert bottom_track(model, data)[2][0] == reason


def test_visual_only_payload_is_transparent_to_bottom_tracking():
    model, data = make_scene([0], "static")
    near = next(i for i in range(model.ngeom) if model.geom_size[i, 0] == pytest.approx(.06))
    model.geom_group[near] = 4
    ranges, _, reasons = bottom_track(model, data)
    assert reasons == ("ok",) * 4
    assert ranges[0] == pytest.approx(ranges[1])
