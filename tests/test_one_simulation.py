"""One active run must survive manual and mission changes without a second plant."""
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from uuv_mujoco.pilot import NEUTRAL, Options, Pilot
from uuv_mujoco.station_setup import Setup
from uuv_mujoco.viser_app import Console


@pytest.mark.parametrize("target", ["sim", "viser", "blue", "subsea"])
def test_make_uses_one_entry_point(target):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(["make", "-n", target, "DEVICE=cuda", "ARGS=--port 24208"], cwd=root,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "-m uuv_mujoco.simulator" in result.stdout
    assert "--port 24208" in result.stdout and "--device cuda" in result.stdout


def moving_station():
    p = Pilot(Mock(), Mock(), Mock(), Options())
    p.process.poll.return_value = None
    p._read_frame = lambda: None
    p.frame = np.r_[1., 0, -3., 0., -2., 1., 0., 0., 0., [2., 2., -2., -2., .01, .01]]
    p.busy = p.manual = True
    p.phase = "Manual"
    p.sticks = (.2, 0., .5, 0.)
    p.last_frame = p.last_input = p.last_activity = time.monotonic() - .03
    p.latest.update(clock={"epoch": 0, "sim_ns": 1_000_000_000},
                    vehicle={"armed": True, "connected": True, "manual_enabled": True},
                    imu={"seq": 8, "capture_s": .98, "arrival_s": .99, "gyro_rad_s": [0., 0., 0.], "accel_m_s2": [0., 0., -9.81]},
                    bar30={"seq": 3, "capture_s": .95, "arrival_s": .97, "pressure_pa": 121000.})
    p.arrivals = dict.fromkeys(p.latest, p.last_frame)
    desk = Console(p, 24208)
    desk.simulation = SimpleNamespace(setup=Setup(), generation=2, pilot=p, scene=object())
    desk.owner = object()
    desk.screen = dict(online=True, enabled=True, armed=True, generation=2, flight_mode="MANUAL",
                       pwm=[1530, 1530, 1470, 1470, 1500, 1500], rtf=1., stamp=time.monotonic())
    return desk


def request(desk, action, *, client=None, **extra):
    message = dict(action=action, run=desk.pilot.run_id, generation=desk.simulation.generation,
                   stamp=time.monotonic(), **extra)
    desk.command(client or desk.owner, message)


def test_moving_manual_mission_manual_is_a_transfer_not_a_new_plant():
    desk = moving_station()
    pilot = desk.pilot
    world = desk.simulation
    original = pilot.frame.copy()
    run = pilot.run_id
    request(desk, "mission_start", mission="survey")
    assert pilot.phase == "Mission" and pilot.sticks == NEUTRAL
    assert not pilot.manual and pilot.busy
    request(desk, "sticks", axes=[1., 0., 0., 0.])
    assert pilot.sticks == NEUTRAL
    assert desk.simulation is world and desk.pilot is pilot and pilot.run_id == run
    np.testing.assert_array_equal(pilot.frame, original)
    pilot.frame[0] += .04
    pilot.frame[2] += .002
    pilot.latest["clock"]["sim_ns"] += 40_000_000
    pilot.latest["imu"]["seq"] += 4
    request(desk, "mission_manual")
    assert pilot.phase == "Manual" and pilot.manual and pilot.sticks == NEUTRAL
    assert desk.simulation is world and pilot.run_id == run and desk.owner is not None
    assert pilot.frame[0] > original[0] and pilot.frame[2] > original[2]
    assert pilot.latest["imu"]["seq"] == 12
    assert [json.loads(c.args[1])["x"] for c in pilot.link.put.call_args_list] == [0., 0.]


def test_render_record_contains_measured_velocity_and_real_solver_count():
    import socket
    from uuv_mujoco.bridge.plant_link import PlantLink

    local, remote = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with local, remote:
        local.setblocking(False)
        link = PlantLink(remote, render=True)
        link.solver_counts = dict(steps=400, contact_steps=2, max_contacts=1)
        pilot = Pilot(SimpleNamespace(_plant_socket=local), None, None, Options())
        q = np.r_[-3., 0., -2., 1., 0., 0., 0., .1]
        v = np.r_[.3, .1, 0., 0., 0., .5, -.1]
        link.draw(SimpleNamespace(time=.2, ncon=0, qpos=q, qvel=v, ctrl=np.zeros(6)))
        pilot._read_frame()
        assert pilot.integration_steps == 400
        np.testing.assert_array_equal(pilot.velocity, v)
        np.testing.assert_array_equal(pilot.frame[2:10], q)
        assert pilot.solver_contact_steps == 2


@pytest.mark.parametrize("fault", ["observer", "run", "generation", "age", "missing", "mode", "slow", "pending"])
def test_mission_cannot_bypass_the_pilot_interlocks(fault):
    desk = moving_station()
    p = desk.pilot
    msg = dict(action="mission_start", run=p.run_id, generation=2, stamp=time.monotonic(), mission="survey")
    if fault == "run":
        msg.update(run="stale")
    if fault == "generation":
        msg.update(generation=1)
    if fault == "age":
        msg["stamp"] -= .5
    if fault == "missing":
        p.arrivals.pop("imu")
    if fault == "mode":
        desk.screen["flight_mode"] = "AUTO"
    if fault == "slow":
        p.options.device = "cuda"
        desk.screen["rtf"] = .79
    if fault == "pending":
        p.events.put("Stop")
    desk.command(object() if fault == "observer" else desk.owner, msg)
    assert p.phase == "Manual" and p.manual and p.link.put.call_count == 0


def test_mission_has_one_driver_and_stale_manual_cannot_resume():
    desk = moving_station()
    p = desk.pilot
    request(desk, "mission_start", mission="survey")
    old = dict(action="sticks", stamp=time.monotonic(), axes=[.9, 0., 0., 0.])
    p.latest["clock"]["sim_ns"] += 800_000_000
    for name in ("imu", "bar30"):
        p.latest[name].update(capture_s=1.76, arrival_s=1.78)
    p.last_send -= .1
    p.tick()
    assert p.link.put.call_count == 2 and json.loads(p.link.put.call_args.args[1])["x"] > 0.
    request(desk, "mission_manual", client=object())
    assert p.phase == "Mission"
    request(desk, "mission_manual")
    desk.command(desk.owner, old)
    assert p.phase == "Manual" and p.sticks == NEUTRAL


def test_live_control_rejects_unsent_frames_and_reused_command_numbers():
    desk = moving_station()
    p, client = desk.pilot, desk.owner
    screen = desk.screen
    screen["visual_v1"] = {"run": p.run_id, "seq": 42}
    desk.samples.append(screen)
    msg = dict(action="sticks", run=p.run_id, seq=42, generation=2, command_id=25, stamp=screen["stamp"],
               axes=[.8, 0., 0., 0.])
    initial = p.sticks
    desk.command(client, dict(msg, stamp=screen["stamp"] + .000001))
    assert p.sticks == initial
    desk.command(client, msg)
    assert p.sticks[0] == pytest.approx(.8*.46)
    desk.screen = dict(screen, stamp=time.monotonic(), visual_v1={"run": p.run_id, "seq": 43})
    desk.samples.append(desk.screen)
    for number in (25, 24, True, -1, None, 2**63):
        desk.command(client, dict(msg, command_id=number, seq=43, stamp=desk.screen["stamp"],
                                  axes=[-.5, 0., 0., 0.]))
        assert p.sticks[0] == pytest.approx(.8*.46)
    desk.command(client, dict(msg, command_id=26, seq=43, stamp=desk.screen["stamp"], axes=[-.5, 0., 0., 0.]))
    assert p.sticks[0] == pytest.approx(-.5*.46)
    desk.command(object(), dict(action="Stop", command_id=0))
    assert p.events.get_nowait() == "Stop"


def test_stop_cancels_pending_start_before_arming(monkeypatch):
    desk = moving_station()
    p = desk.pilot
    p.busy = p.manual = False
    p.phase = "Ready"
    p.latest["vehicle"]["armed"] = False
    arm = Mock()
    monkeypatch.setattr("uuv_mujoco.pilot._set_armed", arm)
    p.events.put("Manual")
    desk.command(object(), dict(action="Stop"))
    p.tick()
    p.tick()
    arm.assert_not_called()
    assert p.phase == "Ready" and not p.busy


@pytest.mark.parametrize("case", ["epoch", "feedback", "lease", "pressure", "clock", "gyro"])
def test_mission_aborts_on_invalid_feedback_or_expired_lease(case, monkeypatch):
    desk = moving_station()
    p = desk.pilot
    p.latest["clock"]["sim_ns"] += 90_000_000_000
    for name in ("imu", "bar30"):
        p.latest[name].update(capture_s=90.95, arrival_s=90.97)
    request(desk, "mission_start", mission="scan")
    assert p.mission.start_ns == 91_000_000_000
    p.latest["clock"]["sim_ns"] += 1_000_000_000
    for name in ("imu", "bar30"):
        p.latest[name].update(capture_s=91.95, arrival_s=91.97)
    arm = Mock()
    monkeypatch.setattr("uuv_mujoco.pilot._set_armed", arm)
    p.tick()
    assert p.phase == "Mission" and p.mission.elapsed == 1.
    if case == "epoch":
        p.latest["clock"]["epoch"] += 1
    if case == "clock":
        p.latest["clock"]["sim_ns"] -= 1
    if case == "pressure":
        p.latest["bar30"]["pressure_pa"] += 8500.
    if case == "gyro":
        p.latest["imu"]["gyro_rad_s"] = [0., 0., float("nan")]
    if case == "feedback":
        p.arrivals["imu"] -= .3
    if case == "lease":
        p.mission.lease -= 1.1
    p.tick()
    assert p.phase == "Disarming" and p.sticks == NEUTRAL
    arm.assert_called_once_with(p.sub, False)


def test_fresh_delivery_of_a_stale_observation_cannot_start_guidance():
    desk = moving_station()
    p = desk.pilot
    p.latest["bar30"].update(capture_s=.05, arrival_s=.10)
    request(desk, "mission_start", mission="survey")
    assert p.phase == "Manual" and not desk.missions.busy


def test_repeat_stop_keeps_disarm_deadline_and_stops_an_unexpected_armed_idle_pilot(monkeypatch):
    desk = moving_station()
    p = desk.pilot
    p.busy = p.manual = False
    p.phase = "Ready"
    arm = Mock()
    monkeypatch.setattr("uuv_mujoco.pilot._set_armed", arm)
    desk.command(object(), {"action": "Stop"})
    p.tick()
    arm.assert_called_once_with(p.sub, False)
    p.until = time.monotonic() - .1
    desk.command(object(), {"action": "Stop"})
    with pytest.raises(RuntimeError, match="Disarm unconfirmed"):
        p.tick()
    assert arm.call_count == 1


def test_manual_can_follow_a_keepalive_on_the_same_display_frame():
    desk = moving_station()
    p = desk.pilot
    request(desk, "mission_start", mission="survey")
    stamp = time.monotonic()
    desk.screen.update(stamp=stamp, visual_v1={"run": p.run_id, "seq": 9})
    desk.samples.append(desk.screen)
    msg = dict(run=p.run_id, stamp=stamp, generation=2, seq=9)
    desk.command(desk.owner, dict(msg, action="mission_keep", command_id=6))
    assert p.mission.last_stamp == stamp
    desk.command(desk.owner, dict(msg, action="mission_manual", command_id=7))
    assert p.phase == "Manual" and p.sticks == NEUTRAL


def test_late_side_view_cannot_bypass_the_pilot_deadline_or_move_another_observer():
    desk = moving_station()
    desk.scene = Mock()
    msg = dict(run=desk.pilot.run_id, stamp=time.monotonic() - .4, generation=2, seq=4)
    desk.screen.update(visual_v1={"run": desk.pilot.run_id, "seq": 12})
    desk.command(desk.owner, dict(msg, action="Side", command_id=1))
    desk.scene.view.assert_called_once_with("Side")
    desk.command(desk.owner, dict(msg, action="mission_start", mission="survey", command_id=2))
    assert desk.pilot.phase == "Manual"
    for change in [dict(command_id=1), dict(run="previous"), dict(generation=1)]:
        desk.command(desk.owner, {**msg, "action": "Pool", "command_id": 3, **change})
    desk.clients.update([desk.owner, object()])
    desk.command(desk.owner, dict(msg, action="Pool", command_id=4))
    desk.scene.view.assert_called_once_with("Side")
