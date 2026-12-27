"""Station behavior without a network, rendering or external control stack."""
import json
import os
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from uuv_mujoco.subsea.echo import EchoConfig
from uuv_mujoco.subsea.scene import SceneConfig
from uuv_mujoco.subsea.session import Session
from uuv_mujoco.subsea.station import Station, echo_packet


@pytest.mark.slow
def test_pause_and_resume_preserve_contact_and_actuator_history():
    session = Session(SceneConfig(cad=False, fixture="valve"), None)
    session.run()
    while session.time < 3.4:
        session.advance()
    pose = session.data.qpos.copy()
    old_controls = session.data.ctrl.copy()
    old_demand = session.plant.demand.copy()
    old_target = session.arm.target.copy()
    assert session.arm.pwm == 1100 and session.packet()["grip"] > 5.
    session.pause()
    session.advance()
    assert not session.plant.enabled
    assert not session.data.ctrl.any()
    assert np.array_equal(session.data.qpos, pose)
    session.run()
    assert np.array_equal(session.data.ctrl, old_controls)
    assert np.array_equal(session.plant.demand, old_demand)
    assert np.array_equal(session.arm.target, old_target)
    assert session.arm.pwm == 1100
    while session.active:
        session.advance()
    assert session.info["pass"] and not session.plant.enabled


def test_manual_input_timeout_disarms_and_requires_reset(monkeypatch):
    session = Session(SceneConfig(cad=False), None)
    clock = [123.]
    monkeypatch.setattr("uuv_mujoco.subsea.session.monotonic", lambda: clock[0])
    session.manual()
    cmd = {"seq": 1, "motion": [1., 0., 0., 0.], "joints": [5., 0., 0., 0.], "pwm": 1100}
    session.demand(cmd)
    session.advance()
    assert session.data.ctrl.any()
    with pytest.raises(ValueError):
        session.demand(cmd)
    with pytest.raises(ValueError):
        session.demand(dict(cmd, seq=2, motion=[0., 0., float("nan"), 0.]))
    clock[0] += .51
    session.advance()
    assert session.state == "stopped" and not session.data.ctrl.any()
    assert session.arm.pwm == 1500 and not session.plant.enabled
    with pytest.raises(ValueError):
        session.run()
    epoch = session.epoch
    session.reset()
    assert session.epoch > epoch and session.state == "ready" and not session.error


def test_offline_station_delegates_time_and_preserves_binary_frame():
    station = Station(SimpleNamespace(trace=None, port=0, water="coastal"),
                      SceneConfig(cad=False), EchoConfig())
    s = station.session
    wire = echo_packet(s.ping, s.epoch)
    n, = struct.unpack("<I", wire[:4])
    meta = json.loads(wire[4:4+n])
    raw = np.frombuffer(wire[4+n:], "<f4").reshape(meta["bins"], meta["beams"])
    np.testing.assert_array_equal(raw, s.ping.intensity)
    assert meta["captured"] <= meta["arrival"] <= s.time
    assert meta["sensor_epoch"] == meta["epoch"] == s.epoch
    before = s.plant.tick
    station.update()
    assert before == s.plant.tick
    s.run()
    station.update()
    assert s.plant.tick == before + s.mission.interval
    station.close()
    assert not s.plant.enabled and not s.data.ctrl.any()


def test_recording_elapsed_time_is_separate_from_sensor_timestamps(tmp_path):
    from uuv_mujoco.subsea.record import Recorder

    source = Session(SceneConfig(cad=False, tool="none"), None)
    with Recorder(tmp_path / "trace") as rec:
        for t in (10., 20., 30.):
            source.data.time = t
            rec.sample(source.mission)
        rec.finish({"pass": True})
    replay = Session(None, None, tmp_path / "trace")
    for relative in (0., 5., 13.44, 20., 0.):
        replay.seek(relative)
        row = replay.packet()
        assert row["elapsed"] == pytest.approx(relative)
        assert row["time"] == pytest.approx(relative+10.)
        replay.seek(row["elapsed"])
        assert replay.time == pytest.approx(relative+10.)


def test_slow_subscriber_receives_only_one_outstanding_frame():
    import asyncio

    from uuv_mujoco.viser_app import Console

    async def check():
        desk = Console(None, 0, viewer_mode="none")
        sent, ack = asyncio.Queue(), asyncio.Queue()

        async def send(payload):
            await sent.put(json.loads(payload)["seq"])
            await ack.get()

        desk.screen = {"seq": 0}
        writer = asyncio.create_task(desk._send(SimpleNamespace(send=send)))
        try:
            assert await asyncio.wait_for(sent.get(), 1.) == 0
            desk.screen = {"seq": 1}
            await asyncio.sleep(.045)
            assert sent.empty()
            desk.screen = {"seq": 9}
            ack.put_nowait("next")
            assert await asyncio.wait_for(sent.get(), 1.) == 9
        finally:
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)
    asyncio.run(check())


def test_preview_can_recover_after_initial_camera_creation_failure(monkeypatch):
    pytest.importorskip("cv2")
    from dataclasses import asdict
    from queue import Queue
    from threading import Event

    from uuv_mujoco.subsea.preview import _worker

    cfg = SceneConfig(cad=False, tool="none")
    s = Session(cfg, None)
    attempts = []
    class FakeCamera:
        def __init__(self, *_):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("transient graphics init")
        def capture(self, *_):
            return np.zeros((8, 12, 3), np.uint8), np.ones((8, 12))
        def close(self):
            pass

    monkeypatch.setattr("uuv_mujoco.subsea.camera.Camera", FakeCamera)
    monkeypatch.setattr("uuv_mujoco.subsea.render.wet_frame", lambda rgb, *args, **kw: rgb)
    inbox, quit_event = Queue(), Event()
    for generation in range(2):
        inbox.put((generation, 1, dict(asdict(s.config), physics_profile=s.scene.profile),
                   s.scene.digest, 0., s.data.qpos.copy(),
                   "subsea_cam", "coastal", True, None))
    results = []
    def receive(packet, timeout):
        results.append(packet)
        if len(results) == 2:
            quit_event.set()
    _worker(inbox, SimpleNamespace(put=receive), quit_event)
    assert results[0][-1] == "transient graphics init"
    assert not results[1][-1] and results[1][-2][:2] == b"\xff\xd8"
    assert len(attempts) == 2


@pytest.mark.parametrize("platform, expected", [("darwin", None), ("linux", "egl")])
def test_preview_worker_defaults_to_egl_only_on_linux(monkeypatch, platform, expected):
    pytest.importorskip("cv2")
    from threading import Event

    # Import what the worker loads lazily before it sees the patched platform.
    from uuv_mujoco.subsea import camera, preview, render  # noqa: F401

    # Setting first makes teardown remove the value that the worker adds.
    monkeypatch.setenv("MUJOCO_GL", "")
    monkeypatch.delenv("MUJOCO_GL")
    monkeypatch.setattr(preview, "sys", SimpleNamespace(platform=platform))
    done = Event()
    done.set()
    preview._worker(None, SimpleNamespace(), done)
    assert os.environ.get("MUJOCO_GL") == expected


def test_standalone_gripper_rejects_arm_camera_but_retains_jaw_views():
    from uuv_mujoco.station_visual import VisualFeed

    session = Session(SceneConfig(tool="gripper", cad=False), EchoConfig())
    feed = VisualFeed("gripper", session.model)
    try:
        assert "wrist" not in feed.camera_ids
        assert {"tool_cam", "jaw_cam"} <= set(feed.camera_ids)
    finally:
        feed.close()
        session.close()


def test_station_serves_only_explicit_offline_field_reports(tmp_path):
    pytest.importorskip("websockets")
    args = SimpleNamespace(trace=None, port=9512, water="coastal", field_review=tmp_path)
    for name in ("comparison.html", "timeline.html", "private.bag"):
        (tmp_path / name).write_text("report " + name)
    cfg = SceneConfig(cad=False, tool="none")
    ws = SimpleNamespace(respond=lambda status, _: SimpleNamespace(status_code=status))
    def get(station, path):
        request = SimpleNamespace(path=path, headers={"Host": "127.0.0.1:9512"})
        return station.request(ws, request)

    server = Station(args, cfg, None)
    try:
        for name in ("comparison.html", "timeline.html"):
            result = get(server, "/field/" + name)
            assert result.status_code == 200 and result.body.decode() == "report " + name
            assert "sandbox allow-scripts" in result.headers["Content-Security-Policy"]
        for path in ("/field/private.bag", "/field/../private.bag", "/field/"):
            assert get(server, path).status_code == 404
    finally:
        server.close()

    args.field_review = None
    plain = Station(args, cfg, None)
    try:
        assert get(plain, "/field/timeline.html").status_code == 404
    finally:
        plain.close()
    args.field_review = tmp_path
    (tmp_path / "timeline.html").unlink()
    (tmp_path / "timeline.html").symlink_to(tmp_path / "private.bag")
    with pytest.raises(ValueError, match="field review"):
        Station(args, cfg, None)


def test_scene_water_and_sonar_configuration_roundtrip():
    s = Session(SceneConfig(cad=False, tool="none"), EchoConfig(beams=8, bins=16, elevation_samples=1))
    payload = {"world": "pipeline", "tool": "none", "vehicle": "heavy", "task": "survey", "seed": 4,
                   "current": [.1, -.2, 0], "echo_range_m": 35., "echo_hz": 5.}
    s.configure(payload)
    assert s.config.current == (.1, -.2, 0) and s.profile.mode == "far"
    assert s.packet()["echo_range_m"] == 35. and s.ping.config.range_m == 35.
    assert s.state == "ready" and not s.plant.enabled
    epoch = s.epoch
    for bad in ({"current": [True, 0, 0]}, {"current": [4, 0, 0]},
                {"echo_range_m": float("nan")}, {"echo_range_m": True}, {"echo_hz": 26},
                {"echo_range_m": 40., "echo_hz": 25.}, {"echo_range_m": 200., "echo_hz": 10.},
                {"echo_hz": None}, {"precise_jaws": 1}, {"precise_jaws": True}):
        with pytest.raises(ValueError):
            s.configure(dict(payload, **bad))
        assert s.epoch == epoch
    s.configure(dict(payload, echo_range_m=None, echo_hz=None))
    assert not s.config.sonar and s.packet()["echo_hz"] is None
    s.configure(dict(payload, echo_range_m=10., echo_hz=10.))
    assert s.config.sonar and s.ping and s.profile.mode == "near"
    s.run()
    with pytest.raises(ValueError):
        s.configure(payload)
    s.pause(abort=True)


def test_scene_jaw_contact_cannot_request_an_unavailable_mesh():
    s = Session(SceneConfig(cad=False, tool="gripper"), None)
    args = {"world": "pool", "tool": "gripper", "vehicle": "standard", "task": "lift", "seed": 3}
    epoch = s.epoch
    for invalid in ("fast", 1, True, None):
        with pytest.raises(ValueError, match="jaw contact"):
            s.configure(dict(args, precise_jaws=invalid))
        assert s.epoch == epoch
    s.configure(dict(args, precise_jaws=False))
    assert not s.config.precise_jaws and s.config.jaw_contact and not s.plant.enabled


def test_interrupt_closes_server_but_does_not_report_a_completed_recording(monkeypatch, tmp_path):
    from uuv_mujoco.subsea import __main__ as cli

    async def interrupt_station(*args):
        raise KeyboardInterrupt

    def interrupt_recording(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("uuv_mujoco.subsea.mission_runtime.execute_common", interrupt_recording)
    from unittest.mock import Mock
    from uuv_mujoco import simulator

    sim = Mock()
    monkeypatch.setattr(simulator, "Simulation", lambda *args: sim)
    monkeypatch.setattr(simulator.Console, "run", interrupt_station)
    monkeypatch.setattr(simulator.signal, "signal", lambda *_: None)
    assert cli.main(["serve", "--viewer", "none"]) == 0
    sim.close.assert_called_once_with()
    sim.reset_mock()
    assert cli.main(["serve", "--controller", "direct-force", "--viewer", "none"]) == 0
    sim.close.assert_called_once_with()
    assert cli.main(["run", "--out", str(tmp_path / "incomplete")]) == 130
