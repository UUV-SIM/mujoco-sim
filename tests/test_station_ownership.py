"""Private control and recording ownership with a simulated operator transport."""
import asyncio
from types import SimpleNamespace
import time
from unittest.mock import AsyncMock, Mock

import pytest

from uuv_mujoco.bridge.plant_link import MISSION_PACKET
from uuv_mujoco.pilot import Options, Pilot
from uuv_mujoco.station_setup import Setup
from uuv_mujoco.viser_app import Console


@pytest.fixture
def station(tmp_path):
    pilot = Pilot(Mock(), Mock(), Mock(), Options(record_path=tmp_path / "current"))
    pilot.phase = "Ready"
    pilot.expected_setup = Setup("heavy", "arm", "echo", True, "pipeline", fixture="inspection")
    pilot.latest.update(
        runtime=dict(run=pilot.run_id, mission=dict(recording=False, saved=False)),
        vehicle=dict(connected=True, armed=False, manual_enabled=True),
        clock=dict(epoch=0, sim_ns=1_000_000_000),
        tool=dict(pwm=1500),
        imu=dict(gyro_rad_s=[0., 0., 0.], capture_s=1., arrival_s=1.),
        bar30=dict(pressure_pa=100000., capture_s=1., arrival_s=1.),
    )
    pilot.last_frame = time.monotonic()
    pilot.arrivals = dict.fromkeys(pilot.latest, pilot.last_frame)
    desk = Console(pilot, 0, viewer_mode="none")
    desk.simulation = SimpleNamespace(setup=pilot.expected_setup, generation=0)
    return desk


def submit(desk, client, action, **fields):
    pilot = desk.pilot
    seq = len(desk.samples) + 1
    row = dict(online=True, enabled=True, stamp=time.monotonic(), flight_mode="MANUAL",
               visual_v1=dict(seq=seq), armed=pilot.latest["vehicle"]["armed"])
    desk.screen = row
    desk.samples.append(row)
    desk.command(client, dict(action=action, stamp=row["stamp"], run=pilot.run_id, generation=0,
                              seq=seq, command_id=seq, **fields))


def test_recorder_has_exclusive_control_but_observer_can_stop(station):
    pilot = station.pilot
    a, b = AsyncMock(), object()
    submit(station, a, "record_start")
    assert station.record_owner is a and pilot.recording
    for action in ("Manual", "Test all", "set_mode", "record_stop"):
        submit(station, b, action)
        assert station.owner is None and pilot.events.empty() and pilot.recording
    submit(station, a, "Manual")
    assert station.owner is a and pilot.events.get_nowait() == "Manual"
    station.command(b, {"action": "Stop"})
    assert pilot.events.get_nowait() == "Stop"
    asyncio.run(station._control(a))
    assert not pilot.recording and station.record_owner is None and station.owner is None
    assert pilot.events.get_nowait() == "Stop"


def test_inspection_needs_current_echo_and_failed_revocation_disarms(station, monkeypatch):
    owner = station.owner = object()
    p = station.pilot
    p.phase, p.busy, p.manual = "Manual", True, True
    p.latest["vehicle"]["armed"] = True
    submit(station, owner, "mission_start", mission="reference")
    assert p.phase == "Manual" and "ECHO" in station.missions.error
    p.latest["echo"] = dict(seq=1, epoch=0, valid=True, capture_s=.85, wave_return_s=.86,
                            arrival_s=.95, jpeg="image")
    p.arrivals["echo"] = time.monotonic()
    submit(station, owner, "mission_start", mission="reference")
    assert p.phase == "Mission"
    p.publish_lease(True)
    assert MISSION_PACKET.unpack(p.sub._plant_socket.send.call_args.args[0])[3]
    disarm = Mock()
    monkeypatch.setattr("uuv_mujoco.pilot._set_armed", disarm)
    p.sub._plant_socket.send.side_effect = BlockingIOError
    submit(station, owner, "mission_manual")
    assert p.phase == "Disarming" and p.busy and not p.manual
    assert "revok" in p.mission.reason and station.owner is owner
    disarm.assert_called_once_with(p.sub, False)
    assert not p.steer([1., 0., 0., 0.], time.monotonic())


def test_disconnected_recorder_cannot_revoke_another_active_owner(station):
    # Exercise cleanup defensively even if an older client left split ownership.
    recorder = station.record_owner = AsyncMock()
    owner = station.owner = object()
    p = station.pilot
    p.recording = True
    p.phase, p.busy = "Mission", True
    p.mission = SimpleNamespace(name="reference", reason="")
    p.publish_lease(True)
    asyncio.run(station._control(recorder))
    p.sub._plant_socket.send.assert_called_once()
    assert station.owner is owner and p.phase == "Mission" and not p.recording
    assert station.record_owner is None and p.events.empty()
    p.transfer(None, time.monotonic())
    assert p.phase == "Manual" and p.manual and p.mission is None
    assert MISSION_PACKET.unpack(p.sub._plant_socket.send.call_args.args[0])[3:] == (False, False)


@pytest.mark.parametrize("reports_saving", [False, True])
def test_writer_gap_cannot_reacquire_recording_or_lock_out_setup(station, reports_saving):
    p, client = station.pilot, object()
    report = p.latest["runtime"]["mission"]
    submit(station, client, "record_start")
    report.update(recording=True)
    submit(station, client, "record_stop")
    report.update(recording=False, saved=False)
    if reports_saving:
        report.update(saving=True)
    submit(station, client, "record_start")
    assert not p.recording and station.record_owner is None
    assert not station._can_configure()
    report.update(saved=True, saving=False)
    submit(station, client, "record_stop")
    assert station._can_configure() and not p.recording and station.record_owner is None
    assert p.sub._plant_socket.send.call_count == 2


def test_writer_status_stays_saving_until_future_finishes():
    from concurrent.futures import Future
    from uuv_mujoco.subsea.live_mission import LiveMission

    live = LiveMission(Mock(config=SimpleNamespace(dt=.0005)), Mock(), None)
    live.finish = Future()
    status = live.status()
    assert status["saving"] and not status["recording"] and not status["saved"]
    live.finish.set_result(None)
    status = live.status()
    assert status["saved"] and not status["recording"] and not status["saving"]


def test_blocked_record_stop_retries_until_sent_while_disarmed(station):
    pilot = station.pilot
    pilot._read_frame = Mock()
    pilot.runtime_identity = Mock()
    pilot.process.poll.return_value = None
    owner = object()
    submit(station, owner, "record_start")
    pilot.latest["runtime"]["mission"]["recording"] = True
    send = pilot.sub._plant_socket.send
    send.reset_mock()
    send.side_effect = [BlockingIOError, BlockingIOError, None]
    submit(station, owner, "record_stop")
    assert station.saving and not pilot.recording and send.call_count == 1
    for _ in range(3):
        pilot.tick()
    assert send.call_count == 3
    assert all(MISSION_PACKET.unpack(call.args[0])[3:] == (False, False)
               for call in send.call_args_list)


@pytest.mark.parametrize("engine", ["legacy", "newton", "mujoco"])
def test_obsolete_engine_cannot_start_a_bench_or_session(engine):
    from uuv_mujoco import pilot

    options = Options(engine=engine)
    with pytest.raises(ValueError, match="SolverMuJoCo"):
        with pilot.bench(options):
            pytest.fail("An obsolete solver must never reach the simulator")
    for setup in (Setup(), None, Setup(direct_force_dt=.0005)):
        with pytest.raises(ValueError, match="SolverMuJoCo"):
            with pilot._session(options, setup):
                pytest.fail("An obsolete solver must never reach the simulator")


def test_live_direct_force_requires_station_clock():
    from uuv_mujoco import pilot

    with pytest.raises(ValueError, match="Live SITL"):
        with pilot._session(Options(), Setup(direct_force_dt=.002)):
            pytest.fail("An invalid live clock must never reach the simulator")
