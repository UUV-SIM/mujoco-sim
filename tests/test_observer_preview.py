from unittest.mock import MagicMock
import mujoco
import numpy as np
from uuv_mujoco.subsea.observer_preview import ObserverPreview


def test_idle_connect_and_close():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="base_link"><camera name="stereo_left"/><geom type="sphere" size=".1"/></body></worldbody></mujoco>')
    preview = ObserverPreview(model)
    client = MagicMock()
    camera, mode = MagicMock(), MagicMock()
    camera.value = 'Off'
    mode.value = 'RGB'
    client.gui.add_dropdown.side_effect = [camera, mode]
    preview.connect(client)
    preview.connect(client)
    preview.offer(np.zeros(model.nq), 1.)
    assert client.gui.add_dropdown.call_count == 2
    assert preview.thread is None and preview.frame is None
    preview.close()
    camera.remove.assert_called_once()
    mode.remove.assert_called_once()
    assert preview.closed


def test_preview_updates_and_hides_stale_frame(monkeypatch):
    import time
    import uuv_mujoco.subsea.observer_preview as module
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="base_link"><camera name="stereo_left"/><geom type="sphere" size=".1"/></body></worldbody></mujoco>')
    class Renderer:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def capture(self, data, name, **kwargs):
            return {'rgb': np.full((180, 320, 3), 27, np.uint8), 'depth_m': np.ones((180, 320)), 'wet': np.full((180, 320, 3), 42, np.uint8)}
    monkeypatch.setattr(module, 'OpticalView', Renderer)
    preview = ObserverPreview(model)
    client = MagicMock()
    camera, mode, status, image = MagicMock(), MagicMock(), MagicMock(), MagicMock()
    camera.value, mode.value = 'Off', 'RGB'
    client.gui.add_dropdown.side_effect = [camera, mode]
    client.gui.add_markdown.return_value = status
    client.gui.add_image.return_value = image
    preview.connect(client)
    camera.value = 'stereo_left'
    camera.on_update.call_args.args[0](None)
    preview.offer(np.zeros(model.nq), 1.)
    deadline = time.monotonic()+2
    while not (image.visible is True) and time.monotonic() < deadline:
        time.sleep(.01)
    assert image.visible is True and image.image[0, 0, 0] == 27
    deadline = time.monotonic()+2
    while image.visible and time.monotonic() < deadline:
        time.sleep(.02)
    assert image.visible is False
    preview.close()
    assert preview.thread is None or not preview.thread.is_alive()


def test_disconnect_removes_controls_and_close_guards_callback():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="base_link"><camera name="stereo_left"/><geom type="sphere" size=".1"/></body></worldbody></mujoco>')
    preview = ObserverPreview(model)
    client = MagicMock()
    camera, mode = MagicMock(), MagicMock()
    camera.value, mode.value = 'Off', 'RGB'
    client.gui.add_dropdown.side_effect = [camera, mode]
    preview.connect(client)
    callback = camera.on_update.call_args.args[0]
    preview.disconnect(client)
    assert not preview.clients
    camera.remove.assert_called_once()
    preview.close()
    callback(None)
    assert preview.thread is None


def test_render_failure_is_reported_and_not_retried(monkeypatch):
    import time
    import uuv_mujoco.subsea.observer_preview as module
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="base_link"><camera name="stereo_left"/><geom type="sphere" size=".1"/></body></worldbody></mujoco>')
    factory = MagicMock(side_effect=RuntimeError('no GL'))
    monkeypatch.setattr(module, 'OpticalView', factory)
    preview = ObserverPreview(model)
    client = MagicMock()
    camera, mode, status = MagicMock(), MagicMock(), MagicMock()
    camera.value, mode.value = 'Off', 'RGB'
    client.gui.add_dropdown.side_effect = [camera, mode]
    client.gui.add_markdown.return_value = status
    preview.connect(client)
    camera.value = 'stereo_left'
    camera.on_update.call_args.args[0](None)
    deadline = time.monotonic() + 2
    while not preview.failed and time.monotonic() < deadline:
        time.sleep(.01)
    assert preview.failed and status.content == 'Camera preview unavailable.'
    preview.offer(np.zeros(model.nq), 2.)
    assert factory.call_count == 1
    preview.close()


def test_switch_during_slow_render_cannot_publish_an_old_image(monkeypatch):
    import threading
    import time
    import uuv_mujoco.subsea.observer_preview as module

    started, release = threading.Event(), threading.Event()
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="base_link"><camera name="stereo_left"/>'
        '<geom type="sphere" size=".1"/></body></worldbody></mujoco>')

    class SlowRenderer:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def capture(self, data, name, **kwargs):
            started.set()
            release.wait(2)
            return {"rgb": np.full((8, 8, 3), 12, np.uint8), "depth_m": np.full((8, 8), 6.)}

    monkeypatch.setattr(module, "OpticalView", SlowRenderer)
    preview = ObserverPreview(model)
    client = MagicMock()
    camera, mode, status, image = MagicMock(), MagicMock(), MagicMock(), MagicMock()
    camera.value, mode.value = "Off", "RGB"
    client.gui.add_dropdown.side_effect = [camera, mode]
    client.gui.add_markdown.return_value = status
    client.gui.add_image.return_value = image
    preview.connect(client)
    try:
        camera.value = "stereo_left"
        camera.on_update.call_args.args[0](None)
        preview.offer(np.zeros(model.nq), 20.)
        assert started.wait(2)
        mode.value = "Depth"
        mode.on_update.call_args.args[0](None)
        release.set()
        time.sleep(.05)
        assert not image.visible
        preview.offer(np.zeros(model.nq), 20.1)
        deadline = time.monotonic() + 2.
        while not image.visible and time.monotonic() < deadline:
            time.sleep(.01)
        assert image.visible and np.all(image.image == 128)
        assert "0–12 m" in status.content
        assert "depth" in status.content.lower()
    finally:
        release.set()
        preview.close()


def test_closed_connection_before_disconnect_callback_never_receives_updates():
    """Viser stops queueing messages before dispatching client disconnect."""
    from types import SimpleNamespace
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="base_link"><camera name="stereo_left"/>'
        '<geom type="sphere" size=".1"/></body></worldbody></mujoco>')
    preview = ObserverPreview(model)
    client = MagicMock()
    queue = SimpleNamespace(done=False)
    client._websock_connection.get_message_buffer.return_value = queue
    camera, mode = MagicMock(), MagicMock()
    camera.value, mode.value = "Off", "RGB"
    client.gui.add_dropdown.side_effect = [camera, mode]
    preview.connect(client)
    try:
        queue.done = True
        status = client.gui.add_markdown.return_value
        status.content = "disconnected"
        camera.value = "stereo_left"
        camera.on_update.call_args.args[0](None)
        preview.offer(np.zeros(model.nq), 1.)
        assert status.content == "disconnected"
        assert preview.thread is None and preview.frame is None
    finally:
        preview.disconnect(client)
        preview.close()
