"""Integrated command fences and trace display without a running solver."""
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest

from uuv_mujoco.subsea.mission import Mission
from uuv_mujoco.subsea.plant import Plant
from uuv_mujoco.subsea.record import Recorder
from uuv_mujoco.subsea.scene import SceneConfig
from uuv_mujoco.viser_app import replay_console


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "archive"
    p = Plant(SceneConfig(world="pool", tool="none", sonar=False, cad=False))
    m = Mission(p)
    with Recorder(path) as recorder:
        p.data.time = 2.
        recorder.sample(m)
        p.data.time = 3.
        p.data.joint("world_joint").qpos[0] += 2
        p.data.joint("world_joint").qpos[3:7] = [2**-.5, 2**-.5, 0., 0.]
        p.demand[:] = 4.
        recorder.sample(m)
        recorder.finish({"pass": True})
    return path


@pytest.mark.parametrize("recorded_engine", ["newton-mujoco", "legacy", "newton", "mujoco"])
def test_read_only_playback_blocks_controls_and_stale_seeks(recording, monkeypatch, recorded_engine):
    import json
    from uuv_mujoco.subsea import mission_runtime

    # Historical solver names are provenance only, never live selections.
    path = recording / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["runtime"]["engine"] = recorded_engine
    if recorded_engine == "legacy":
        setup = manifest["runtime"]["setup"]
        setup["legacy_dt"] = setup.pop("direct_force_dt")
    path.write_text(json.dumps(manifest))

    monkeypatch.setattr(mission_runtime, "open_assembly", Mock(side_effect=AssertionError("No solver")))
    monkeypatch.setattr(mujoco, "mj_step", Mock(side_effect=AssertionError("No integration")))
    desk = replay_console(recording, 26400, "none")
    viewer = object()
    desk.clients.add(viewer)
    desk.update()
    try:
        s = desk.screen
        assert desk.pilot is None and not s["visual_v1"]["can_control"]
        assert s["engine"] == recorded_engine
        assert s["playback"]["position"] == 2.
        packet = dict(run=s["visual_v1"]["run"], seq=s["visual_v1"]["seq"],
                      stamp=s["stamp"], generation=s["generation"])
        for index, action in enumerate(("Manual", "mission_start", "record_start", "tool", "reset", "Stop",
                                        "configure", "replay_exit")):
            desk.command(viewer, dict(packet, command_id=index, action=action))
        assert desk.owner is None and desk.replay is not None
        seek = dict(packet, action="replay_seek", value=3., command_id=11)
        for bad in ({"run": "old"}, {"generation": -1}, {"seq": 0}, {"stamp": s["stamp"] - 1.},
                    {"value": 3.1, "command_id": 9}, {"value": np.nan, "command_id": 10}):
            desk.command(viewer, seek | bad)
            assert desk.replay.position == 2.
        desk.command(viewer, seek)
        desk.command(viewer, seek | {"value": 2.5})
        desk.next_sample = 0.
        desk.update()
        assert desk.screen["playback"]["position"] == 3.
        assert desk.screen["attitude"][0] == pytest.approx(90.)
        assert desk.screen["demand"] == [4.] * len(desk.screen["channels"])
        assert desk.screen["pwm"] is None and desk.screen["gyro"] is None
    finally:
        desk.visual.close()


def test_clock_snapshot_does_not_mix_the_next_imu_or_reuse_an_old_epoch(monkeypatch):
    import json
    from types import SimpleNamespace

    from uuv_mujoco.pilot import Options, Pilot, ROOT
    from uuv_mujoco.subsea.gateway import samples

    monkeypatch.setattr("time.monotonic", lambda: 10.)
    pilot = Pilot(Mock(), Mock(), Mock(), Options())

    def receive(name, seq=1, **data):
        payload = Mock()
        payload.to_bytes.return_value = json.dumps(dict(seq=seq, **data)).encode()
        pilot.receive(SimpleNamespace(key_expr=ROOT + name, payload=payload))

    receive("vehicle", manual_enabled=True)
    receive("bar30", pressure_pa=100000., capture_s=.9, arrival_s=.95)
    receive("imu", gyro_rad_s=[0., 0., 0.], capture_s=.98, arrival_s=.99)
    receive("clock", epoch=0, sim_ns=1_000_000_000)
    receive("imu", seq=2, gyro_rad_s=[1., 0., 0.], capture_s=1.015, arrival_s=1.02)
    assert samples(pilot, 9.999)[2][0] == 0.
    receive("clock", seq=2, epoch=0, sim_ns=1_020_000_000)
    assert samples(pilot, 10.)[2][0] == 1.
    assert samples(pilot, 10.25) is None
    receive("clock", seq=3, epoch=1, sim_ns=1_030_000_000)
    assert samples(pilot, 10.) is None


def test_station_termination_cancels_main_task_and_awaits_cleanup(monkeypatch):
    import asyncio
    import signal
    from types import SimpleNamespace
    from uuv_mujoco import simulator

    calls = []

    def register(loop, signum, callback):
        assert signum == signal.SIGTERM
        loop.call_soon(callback)

    async def station(args, setup):
        try:
            await asyncio.sleep(1)
            pytest.fail("Shutdown did not cancel the station")
        finally:
            await asyncio.sleep(0)
            calls.append("cleanup")

    monkeypatch.setattr(asyncio.SelectorEventLoop, "add_signal_handler", register)
    monkeypatch.setattr(asyncio.SelectorEventLoop, "remove_signal_handler", lambda loop, sig: True)
    monkeypatch.setattr(simulator, "run_station", station)
    args = SimpleNamespace(calibration_only=False, viewer="none")
    assert simulator.launch(args, None, Mock()) == 0
    assert calls == ["cleanup"]


def test_explicit_denial_neutralizes_and_requires_new_disarmed_heartbeat(monkeypatch):
    import json
    from types import SimpleNamespace
    from uuv_mujoco.pilot import Options, Pilot

    pytest.importorskip("mavsdk.plugins.mavlink_direct")
    monkeypatch.setattr("time.monotonic", lambda: 10.)
    pilot = Pilot(Mock(), Mock(), Mock(), Options())
    pilot.process.poll.return_value = None
    pilot._read_frame = Mock()
    pilot.phase = "Ready"
    pilot.sub._sysid = 1
    pilot.sub._direct.send_command.side_effect = [
        SimpleNamespace(message_name="COMMAND_ACK", system_id=1, component_id=1,
                        fields_json=json.dumps({"command": 400, "result": result})) for result in (2, 0)]
    pilot.latest["vehicle"] = dict(armed=False, connected=True)
    pilot.last_frame = pilot.arrivals["vehicle"] = pilot.arrivals["clock"] = 10.
    pilot.events.put("Manual")
    pilot.tick()
    assert pilot.busy and not pilot.manual and pilot.phase == "Disarming"
    assert "denied" in pilot.arm_error
    assert pilot.sub._direct.send_command.call_count == 2
    pilot.sub.read.side_effect = [TimeoutError(), {"base_mode": 0}]
    pilot.tick()
    pilot.sub.read.assert_called_once_with("HEARTBEAT", timeout=0, max_age=0.)
    assert pilot.busy
    pilot.tick()
    assert not pilot.busy and pilot.phase == "Ready" and pilot.status == pilot.arm_error
