"""The default viewer and the composed viewer must show the same pool finish."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import mujoco as mj
import numpy as np
import pytest

from uuv_mujoco.subsea.display import Display
from uuv_mujoco.subsea.scene import SceneConfig, build
from uuv_mujoco.viser_scene import PoolScene

RESEARCH = "uuv_mujoco/scenes/bluerov2_research_pool_scene.xml"


def _client():
    client = MagicMock()
    client.gui.add_checkbox.return_value.value = True
    client.camera = SimpleNamespace()
    return client


def _connected(server):
    client = _client()
    server.get_clients.return_value = {7: client}
    server.on_client_connect.call_args.args[0](client)
    return client


def _composed(server, world="pool", vehicle="standard"):
    model = build(SceneConfig(vehicle=vehicle, world=world, tool="none", dvl=False)).model
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    if "_subsea_display" not in vars(server):
        server._subsea_display = None
        server._subsea_connect_registered = False
    root = server.scene.add_frame.return_value
    root.position = np.zeros(3)
    return Display(server, model, data)


def test_default_and_dvl_off_share_actual_photoreal_layers_and_views():
    a, b = MagicMock(), MagicMock()
    default = PoolScene(a, RESEARCH)
    composed = _composed(b)
    x, y = _connected(a), _connected(b)
    assert not a.scene.add_grid.called
    for client, name in ((x, "stereo_left"), (y, "subsea_cam")):
        sources = [c.args[1] for c in client.gui.add_dropdown.call_args_list if c.args[0] == "Camera"]
        assert len(sources) == 1 and name in sources[0] and sources[0][0] == "Off"
        assert client.gui.add_checkbox.call_args.args[0] == "Underwater"
        assert client.scene.add_glb.call_args.args[1][:4] == b"glTF"
    for mode, other in (("Orbit", "follow"), ("Side", "side"), ("Pool", "overview")):
        default.view(mode)
        composed.set_view(other)
        assert x.camera.fov == y.camera.fov
        assert x.camera.near == y.camera.near
        if mode != "Pool":
            assert x.camera.fov == pytest.approx(.59)
            np.testing.assert_allclose(x.camera.position - x.camera.look_at, y.camera.position - y.camera.look_at)
        for c in (x, y):
            assert c.scene.configure_fog.call_args.kwargs["enabled"] == (mode != "Pool")
    assert np.allclose(default.pool_center, [0., 0., -2.5])


def test_local_toggle_and_cleanup_across_map_replacement():
    server = MagicMock()
    pool = _composed(server)
    a = _connected(server)
    b = _client()
    server.on_client_connect.call_args.args[0](b)
    server.get_clients.return_value = {7: a, 8: b}
    setting = a.gui.add_checkbox.return_value
    setting.value = False
    setting.on_update.call_args.args[0](SimpleNamespace(client=a, target=setting))
    assert not a.scene.add_glb.return_value.visible
    assert not a.scene.configure_fog.call_args.kwargs["enabled"]
    assert b.scene.configure_fog.call_args.kwargs["enabled"]
    pool.set_view("side")
    assert not a.scene.configure_fog.call_args.kwargs["enabled"]
    assert b.scene.configure_fog.call_args.kwargs["enabled"]
    _composed(server, world="pipeline")
    for client in (a, b):
        client.scene.add_glb.return_value.remove.assert_called_once()
        client.gui.add_checkbox.return_value.remove.assert_called_once()
    assert server.on_client_connect.call_count == 1
    assert server.scene.add_mesh_trimesh.call_args.args[0] == "/Subsea/Seabed"
    assert not _connected(server).gui.add_checkbox.called


@pytest.mark.parametrize("name", ("heavy", "scout"))
def test_composed_pool_keeps_physical_targets_and_other_hulls(name):
    server = MagicMock()
    display = _composed(server, vehicle=name)
    client = _connected(server)
    assert client.scene.add_glb.called
    assert all(c.args[0] != "/Subsea/Seabed" for c in server.scene.add_mesh_trimesh.call_args_list)
    assert display.model.geom("piling_target_0").id >= 0
    assert 0 in display.bodies


def test_disconnect_does_not_enqueue_work_on_a_stopped_viser_executor():
    import asyncio
    import inspect

    for default in (True, False):
        server = MagicMock()
        view = PoolScene(server, RESEARCH) if default else _composed(server)
        client = _connected(server)
        callback = server.on_client_disconnect.call_args.args[0]
        assert inspect.iscoroutinefunction(callback)
        asyncio.run(callback(client))
        assert not view.preview.clients
        assert not view.pool.layers
