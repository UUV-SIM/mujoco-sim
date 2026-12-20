"""Requested mechanical configuration must be explicit and reproducible."""
from dataclasses import replace
import json
import shutil

import numpy as np
import pytest

from uuv_mujoco.station_setup import Setup
from uuv_mujoco.subsea import hardware
from uuv_mujoco.subsea.scene import SceneConfig, build

BASE = dict(vehicle="standard", world="wreck", sonar="echo", tool="gripper", dvl=True)
PRECISE = dict(asset_id="newton-r3", quality="precise", echo_tilt_deg=20)


def test_new_loadouts_select_proxy_independently_of_hardware_cache(tmp_path, monkeypatch):
    config = Setup.parse(BASE).scene_config()
    assert config.echo_tilt_deg == 5.
    assert not hardware.resolve(config).precise_jaws
    original = build(config).model
    monkeypatch.setenv("UUV_SUBSEA_ASSETS", str(tmp_path))
    empty = build(config).model
    for m in (empty, original):
        np.testing.assert_allclose(m.site("echo_site").quat,
                                   [np.cos(np.deg2rad(2.5)), 0., np.sin(np.deg2rad(2.5)), 0.], atol=1.e-7)
    def contacts(m):
        return [(m.geom(i).name, m.geom_size[i].tolist(), m.geom_pos[i].tolist(), m.geom_quat[i].tolist())
                for i in range(m.ngeom) if m.geom_contype[i] or m.geom_conaffinity[i]]
    assert contacts(empty) == contacts(original)
    with pytest.raises(ValueError, match="Missing"):
        build(Setup.parse(BASE, PRECISE).scene_config())


def test_instrument_selection_survives_transport_and_map_changes():
    setup = Setup.parse(BASE, PRECISE)
    assert setup == Setup.parse(setup.wire())
    for world in ("pool", "pipeline", "wreck"):
        c = replace(setup, world=world).scene_config()
        assert c.echo_tilt_deg == 20. and c.precise_jaws
    assert SceneConfig(world="wreck").echo_tilt_deg == 20.
    assert SceneConfig(world="pool").echo_tilt_deg == 5.


@pytest.mark.parametrize("bad", [True, [], {"asset_id": "newton-r3"}, {"quality": "proxy"},
                                {"echo_tilt_deg": True}, {"echo_tilt_deg": 15}, {"extra": 2},
                                dict(PRECISE, quality="auto"), dict(PRECISE, asset_id="../newton-r3")])
def test_malformed_visual_selection_is_not_accepted(bad):
    with pytest.raises(ValueError):
        Setup.parse(BASE, bad)


@pytest.mark.parametrize("change", [dict(tool="none"), dict(sonar="off"), dict(sonar="ping360")])
def test_missing_mount_refuses_request(change):
    with pytest.raises(ValueError):
        Setup.parse(dict(BASE, **change), PRECISE)


def test_bad_prepared_part_and_wrong_source_fail_closed(tmp_path, monkeypatch):
    source = hardware.asset_dir()
    if not (source / "catalogue.json").is_file():
        pytest.skip("requires prepared local hardware")
    for name in ("catalogue.json", "newton"):
        if (source/name).is_dir():
            shutil.copytree(source/name, tmp_path/name)
        else:
            shutil.copyfile(source/name, tmp_path/name)
    monkeypatch.setenv("UUV_SUBSEA_ASSETS", str(tmp_path))
    cfg = replace(Setup.parse(BASE, PRECISE).scene_config(), hardware=False)
    assert hardware.resolve(cfg).precise_jaws
    source = tmp_path / "catalogue.json"
    old = source.read_bytes()
    doc = json.loads(old)
    doc["source_sha256"][next(iter(hardware.SOURCES))] = "wrong"
    source.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="archive|catalogue"):
        hardware.resolve(cfg)
    source.write_bytes(old)
    (tmp_path/"newton/contact.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="contact.json"):
        hardware.resolve(cfg)
    (tmp_path/"newton/body.stl").unlink()
    with pytest.raises(ValueError, match="body.stl"):
        hardware.resolve(cfg)
