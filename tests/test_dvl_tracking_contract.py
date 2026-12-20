"""Raw A50 echoes and usable bottom returns are different observations."""
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from uuv_mujoco.bridge.dvl_a50_sensor_model import beam_directions_frd
from uuv_mujoco.bridge.ros2_dvl_beam_geometry import bottom_track, dvl_beam_geometry_from_mujoco
from uuv_mujoco.station_setup import Setup
from uuv_mujoco.subsea.mission import Mission
from uuv_mujoco.subsea.plant import Plant
from uuv_mujoco.subsea.scene import build


def _bridge(model):
    return SimpleNamespace(model=model, _base_id=model.body("base_link").id, _water_surface_z=0.,
                           _dvl_site_id=model.site("dvl_site").id,
                           _dvl_sensor_model=SimpleNamespace(directions_frd=beam_directions_frd()))


def test_absent_dvl_does_not_cast_or_increment_mission_loss():
    p = Plant(Setup("scout", "none", "off", False, "wreck").scene_config())
    mission = Mission(p)
    mission._scan(0., None)
    mission._scan(.1, None)
    assert mission.dvl is None and mission.dvl_total == mission.dvl_lost == 0


def _wreck():
    scene = build(Setup("standard", "none", "off", True, "wreck").scene_config())
    m = scene.model
    data = mj.MjData(m)
    mj.mj_forward(m, data)
    root = ET.fromstring(scene.xml)
    world = root.find("worldbody")
    site = data.site("dvl_site")
    # Isolate the near obstruction from the real Wreck floor at the original spawn.
    for i, kind in enumerate(("self", "moving", "display", "fixed")):
        direction = site.xmat.reshape(3, 3) @ beam_directions_frd()[i]
        position = site.xpos + .6 * direction
        if kind == "self":
            parent = world.find("body[@name='base_link']")
            position -= data.xpos[m.body("base_link").id]
        else:
            parent = world
        body = ET.SubElement(parent, "body", pos=" ".join(map(str, position)))
        if kind in ("moving", "self"):
            ET.SubElement(body, "joint", type="hinge", axis="1 0 0")
        ET.SubElement(body, "geom", name=kind, type="sphere", size=".06", mass=".1",
                      group="4" if kind == "display" else "0")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data


def test_wreck_first_physical_hits_occlude_without_recast():
    m, d = _wreck()
    bridge = _bridge(m)
    ranges, incidence = dvl_beam_geometry_from_mujoco(bridge, d)
    mission = bottom_track(m, d)
    assert mission == (ranges, incidence, ("self", "moving", "ok", "ok"))
    assert ranges[:2] == (None, None) and incidence[:2] == (0., 0.)
    assert ranges[2] > 1. and ranges[3] == pytest.approx(.54)
    from uuv_mujoco.bridge.ros2_dvl_beam_geometry import beam_returns, prepare_beams
    raw = beam_returns(prepare_beams(bridge, d))
    assert raw.ranges[:2] == pytest.approx([.54, .54])
    assert [m.geom(i).name for i in raw.ids[:2]] == ["self", "moving"]
    assert raw.incidence[:2] == pytest.approx([1., 1.])
    bridge._surface_height_sampler = lambda xyz, t: xyz[2]
    assert dvl_beam_geometry_from_mujoco(bridge, d) == ((None,)*4, (0.,)*4)
    assert bottom_track(m, d, surface_z=d.site("dvl_site").xpos[2])[2] == ("dry",)*4
    with pytest.raises(ValueError, match="surface"):
        bottom_track(m, d, surface_z=float("nan"))


@pytest.mark.parametrize("vehicle", ["standard", "heavy", "scout"])
def test_wreck_native_and_mission_same_bottom(vehicle):
    scene = build(Setup(vehicle, "none", "off", True, "wreck").scene_config())
    m = scene.model
    d = mj.MjData(m)
    for position in ((0, 0, -3.2), (10.2, 4., -1.5), (20, 1.8, -2.8)):
        d.qpos[:3] = position
        mj.mj_forward(m, d)
        native = dvl_beam_geometry_from_mujoco(_bridge(m), d)
        mission = bottom_track(m, d)
        assert native == mission[:2] and mission[2].count("ok") >= 3
