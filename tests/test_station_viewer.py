"""Check the native station viewer's passive frame and lifecycle contracts."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import mujoco
import numpy as np
import pytest

from uuv_mujoco import station_viewer
from uuv_mujoco.station_viewer import NativeViewer, SOCKET_TYPE, apply_frame


def model_and_data():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="base_link"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
    </worldbody></mujoco>''')
    return model, mujoco.MjData(model)


def test_apply_frame_updates_pose_and_clock_without_advancing_physics():
    model, data = model_and_data()
    frame = np.array([4., 0., 1., 2., 3., 1., 0., 0., 0.])
    assert apply_frame(model, data, frame)
    assert data.time == 4.
    np.testing.assert_allclose(data.qpos, frame[2:])
    np.testing.assert_allclose(data.xpos[model.body('base_link').id], [1., 2., 3.])
    assert np.all(data.qvel == 0.)


def test_invalid_frame_leaves_visual_state_unchanged():
    model, data = model_and_data()
    before = data.qpos.copy()
    assert not apply_frame(model, data, np.array([np.nan] * (2 + model.nq)))
    assert not apply_frame(model, data, np.array([1., 2.]))
    np.testing.assert_equal(data.qpos, before)
    assert data.time == 0.


def test_missing_display_is_nonblocking_and_closes(monkeypatch):
    monkeypatch.setattr('uuv_mujoco.station_viewer.sys.platform', 'linux')
    monkeypatch.delenv('DISPLAY', raising=False)
    monkeypatch.delenv('WAYLAND_DISPLAY', raising=False)
    viewer = NativeViewer(Path('/does/not/matter.xml'))
    viewer.start()
    assert viewer.status == 'unavailable'
    viewer.update(np.array([0.]))
    viewer.close()
    assert viewer.status == 'closed'


@pytest.mark.parametrize("platform, expected", [
    ("darwin", str(Path("/venv/bin/mjpython"))),
    ("linux", "/venv/bin/python"),
])
def test_child_interpreter_matches_platform(monkeypatch, platform, expected):
    monkeypatch.setattr(station_viewer, "sys",
                        SimpleNamespace(platform=platform, executable="/venv/bin/python"))
    assert station_viewer._python() == expected


def test_child_returns_when_datagram_peer_resets(monkeypatch, tmp_path):
    scene = tmp_path / "scene.xml"
    scene.write_text('<mujoco><worldbody><body name="base_link"/></worldbody></mujoco>')
    connection = Mock()
    connection.recv.side_effect = ConnectionResetError
    window = MagicMock()
    # One pass only, so a missed return fails instead of looping forever.
    window.__enter__.return_value.is_running.side_effect = [True, False]
    monkeypatch.setattr("mujoco.viewer.launch_passive", lambda *args, **kwargs: window)
    monkeypatch.setattr(station_viewer, "select",
                        SimpleNamespace(select=lambda *_: ([connection], [], [])))
    station_viewer._run(scene, connection)
    # A normal loop exit would also report the window as closed.
    connection.send.assert_called_once_with(b"R")


def test_update_drops_when_child_cannot_keep_up(monkeypatch):
    viewer = NativeViewer(Path('scene.xml'))
    sent = []
    class CongestedSocket:
        def send(self, value):
            sent.append(value)
            raise BlockingIOError
        def recv(self, _):
            raise BlockingIOError
        def close(self):
            pass
    class Alive:
        def poll(self):
            return None
        def wait(self, timeout):
            return 0
    viewer._socket = CongestedSocket()
    viewer._process = Alive()
    viewer._status = 'running'
    viewer.update(np.array([1., 2., 3.]))
    assert len(sent) == 1
    viewer.close()
    viewer.update(np.array([4.]))
    assert len(sent) == 1


def test_status_tracks_window_ready_close_and_failed_start():
    viewer = NativeViewer(Path('scene.xml'))
    class StatusSocket:
        def __init__(self):
            self.messages = [b'R']
        def recv(self, _):
            if self.messages:
                return self.messages.pop(0)
            raise BlockingIOError
        def close(self):
            pass
    class Process:
        returncode = None
        def poll(self):
            return self.returncode
        def wait(self, timeout):
            return 0
    pipe, process = StatusSocket(), Process()
    viewer._socket = pipe
    viewer._process = process
    viewer._status = 'starting'
    assert viewer.status == 'running'
    pipe.messages.append(b'C')
    assert viewer.status == 'closed'
    viewer._status = 'starting'
    process.returncode = 1
    assert viewer.status == 'unavailable'
    viewer.close()


def test_sender_does_not_repeat_poses_or_starve_a_new_sample(monkeypatch):
    import socket
    from uuv_mujoco import station_viewer

    t = iter([1., 1.018, 1.04, 1.08, 1.12])
    monkeypatch.setattr(station_viewer.time, "monotonic", lambda: next(t))
    viewer = NativeViewer(Path("scene.xml"))
    viewer._status = "running"
    a, b = socket.socketpair(socket.AF_UNIX, SOCKET_TYPE)
    with a, b:
        a.setblocking(False)
        b.setblocking(False)
        viewer._socket = a
        for stamp in (5., 5., 5., 5.04, 0.):
            viewer.update(np.array([stamp]))
        delivered = []
        while True:
            try:
                delivered.append(np.frombuffer(b.recv(32), dtype="<f8")[0])
            except BlockingIOError:
                break
        assert delivered == [5., 5.04, 0.]


def test_sender_absorbs_polling_jitter_without_bursting(monkeypatch):
    from uuv_mujoco import station_viewer
    import socket

    viewer = NativeViewer(Path("scene.xml"))
    viewer._status = "running"
    a, b = socket.socketpair(socket.AF_UNIX, SOCKET_TYPE)
    with a, b:
        a.setblocking(False)
        b.setblocking(False)
        viewer._socket = a
        clock = iter([1., 1.031, 1.08, 1.081])
        monkeypatch.setattr(station_viewer.time, "monotonic", lambda: next(clock))
        for t in (0., .04, .08, .12):
            viewer.update(np.array([t]))
        delivered = []
        while True:
            try:
                delivered.append(np.frombuffer(b.recv(32), dtype="<f8")[0])
            except BlockingIOError:
                break
        assert delivered == [0., .04, .08]
