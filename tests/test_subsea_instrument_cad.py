from xml.etree import ElementTree as ET

import numpy as np
import pytest

from uuv_mujoco.subsea.instrument_cad import _convert_stl, apply_instruments
from uuv_mujoco.subsea.vehicle import add_vehicle


@pytest.mark.parametrize('vehicle', ['standard', 'heavy', 'scout'])
@pytest.mark.parametrize('sonar', [True, False])
def test_apply_preserves_sites_and_physics(tmp_path, vehicle, sonar):
    root = ET.Element('mujoco')
    ET.SubElement(root, 'asset')
    ET.SubElement(root, 'worldbody')
    ET.SubElement(root, 'actuator')
    base, _ = add_vehicle(root, vehicle, False, (0, 0, 0), sonar=sonar)
    before_sites = [ET.tostring(s) for s in base.findall('site')]
    before_camera = ET.tostring(base.find("camera[@name='subsea_cam']"))
    before_physics = [ET.tostring(g) for g in base.findall('geom') if g.get('group') != '4']
    (tmp_path / 'echo.stl').touch()
    for part in ("lumen", "lumen_window", "lumen_fasteners"):
        (tmp_path / (part + ".stl")).touch()
    apply_instruments(root, base, tmp_path)
    assert before_sites == [ET.tostring(s) for s in base.findall('site')]
    assert before_camera == ET.tostring(base.find("camera[@name='subsea_cam']"))
    assert before_physics == [ET.tostring(g) for g in base.findall('geom') if g.get('group') != '4']
    assert (base.find("geom[@name='instrument_echo_visual']") is not None) == sonar
    for geom in base.findall('geom'):
        if geom.get('name', '').startswith('instrument_'):
            assert (geom.get('group'), geom.get('contype'), geom.get('conaffinity'), geom.get('mass')) == ('4', '0', '0', '0')
    assert len(base.findall("geom[@mesh='instrument_lumen']")) == 2


def test_invalid_stl(tmp_path):
    p = tmp_path / 'bad.stl'
    p.write_bytes(b'bad')
    with pytest.raises(ValueError):
        _convert_stl(p, tmp_path / 'out.stl', (0, 1, 2), (1, 1, 1))


def test_lamp_face_and_light_share_the_same_mount_frame():

    from uuv_mujoco.subsea.hardware import asset_dir
    from uuv_mujoco.subsea.plant import Plant
    from uuv_mujoco.subsea.scene import SceneConfig

    if not (asset_dir() / "catalogue.json").exists():
        pytest.skip("requires the prepared manufacturer CAD")

    plant = Plant(SceneConfig(world="pool", vehicle="standard", tool="none"))
    for side in ("left", "right"):
        light = plant.data.site("lamp_" + side)
        lens = plant.model.geom("lamp_lens_" + side)
        mesh = int(lens.dataid[0])
        first = plant.model.mesh_vertadr[mesh]
        verts = plant.model.mesh_vert[first:first + plant.model.mesh_vertnum[mesh]]
        placement = plant.data.geom(lens.id)
        world = verts @ placement.xmat.reshape(3, 3).T + placement.xpos
        local = (world - light.xpos) @ light.xmat.reshape(3, 3)
        # The emitting disk sits just in front of the actual lens dome.
        assert np.max(local[:, 0]) == pytest.approx(-.001, abs=1e-5)
        assert np.max(np.abs(local[:, 1:].min(0) + local[:, 1:].max(0))) < 2e-5
        assert plant.model.mesh_facenum[mesh] == 21606
        assert int(lens.contype[0]) == int(lens.conaffinity[0]) == 0
