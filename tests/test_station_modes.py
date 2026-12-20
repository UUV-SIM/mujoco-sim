"""Viser flight mode requests target only the managed ArduSub, independently of arming."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from uuv_mujoco import viser_app
from uuv_mujoco.pilot import NEUTRAL, Options, Pilot
from uuv_mujoco.sim.transport.ardusub_modes import ARDUSUB_MODE_FALLBACKS


@pytest.fixture
def station(monkeypatch):
    clock = SimpleNamespace(now=100., received=99.5)
    monkeypatch.setattr(viser_app.time, "monotonic", lambda: clock.now)
    monkeypatch.setitem(sys.modules, "mavsdk.plugins.mavlink_direct", SimpleNamespace(
        MavlinkMessage=SimpleNamespace, MavlinkDirectResult=SimpleNamespace(SUCCESS=1)))
    heartbeat = dict(type=12, autopilot=3, base_mode=81, custom_mode=19)

    def read(name, timeout, max_age):
        assert timeout == 0
        if name != "HEARTBEAT" or clock.now - clock.received > max_age:
            raise TimeoutError
        return heartbeat.copy()

    sub = Mock(_sysid=42, _plant_socket=object(), read=read)
    pilot = Pilot(sub, Mock(), Mock(), Options())
    pilot.tick = Mock()
    pilot.phase, pilot.frame = "Ready", np.ones(21)
    pilot.latest["vehicle"] = dict(connected=True, armed=False, manual_enabled=True)
    pilot.latest["clock"] = dict(sim_ns=1000)
    desk = viser_app.Console(pilot, 8765)
    client = object()
    desk.clients.add(client)
    desk.has_missions = True

    def update(elapsed=.06):
        clock.now += elapsed
        pilot.last_frame = pilot.arrivals["clock"] = pilot.arrivals["vehicle"] = clock.now
        desk.update()
        return desk.screen

    def command(mode="ALT_HOLD", sender=client, stamp=None):
        desk.command(sender, dict(action="set_mode", mode=mode, stamp=clock.now if stamp is None else stamp))

    send = sub._direct.send_command_async

    def ack(result=0, transport=1, **fields):
        _, callback, inbox = send.call_args.args
        data = dict(message_name="COMMAND_ACK", system_id=42, component_id=1,
                    fields_json=json.dumps(dict(command=176, result=result)))
        callback(transport, SimpleNamespace(**(data | fields)), inbox)

    update()
    return SimpleNamespace(desk=desk, pilot=pilot, client=client, clock=clock, sub=sub, heartbeat=heartbeat,
                           update=update, command=command, send=send, ack=ack)


@pytest.mark.parametrize(("mode", "mode_id"), ARDUSUB_MODE_FALLBACKS.items())
def test_modes_target_only_autopilot_and_wait_for_observed_state(station, mode, mode_id):
    s = station
    s.heartbeat["custom_mode"] = 0 if mode == "MANUAL" else 19
    old = s.update()["flight_mode"]
    s.command(mode)
    s.send.assert_called_once()
    request = s.send.call_args.args[0]
    assert (request.message_name, request.target_system_id, request.target_component_id) == ("COMMAND_LONG", 42, 1)
    assert json.loads(request.fields_json) == dict(target_system=42, target_component=1, command=176,
                                                   param1=1, param2=mode_id)
    s.ack()
    row = s.update()
    assert row["mode_pending"] == mode and row["flight_mode"] == old
    s.heartbeat["custom_mode"] = mode_id
    assert s.update()["mode_pending"] == mode  # Cached data predating the command cannot confirm it.
    s.clock.received = s.clock.now
    row = s.update()
    assert row["flight_mode"] == mode and not row["mode_pending"] and not row["mode_error"]
    assert not row["armed"] and s.pilot.events.empty()
    s.sub._direct.send_command.assert_not_called()


def test_heartbeat_precedes_ack_and_external_mode_changes_are_visible(station):
    s = station
    s.command()
    s.clock.received = s.clock.now + .02
    s.heartbeat["custom_mode"] = 2
    row = s.update()
    assert row["flight_mode"] == "ALT_HOLD" and row["mode_pending"]
    s.ack()
    assert not s.update()["mode_pending"]
    s.heartbeat["custom_mode"] = 0
    assert s.update()["flight_mode"] == "STABILIZE"
    s.heartbeat["custom_mode"] = 73
    assert "73" in s.update()["flight_mode"]
    s.clock.received -= 3
    assert s.update()["flight_mode"] is None


@pytest.mark.parametrize("bad", [None, 2, False, "2", "UNKNOWN", "MOTOR_DETECT", "SURFTRAK", [], {}, "MANUAL"])
def test_disallow_unlisted_or_redundant_modes(station, bad):
    station.command(bad)
    station.send.assert_not_called()


@pytest.mark.parametrize("case", ["stale", "future", "no_link", "heartbeat", "wrong_vehicle", "armed",
                                  "no_clock", "disabled", "motion", "owner", "mission", "offline", "frame"])
def test_mode_access_checks_real_state_at_dispatch(station, case):
    s = station
    if case == "stale":
        s.clock.now += .25
    if case == "no_link":
        s.sub._plant_socket = None
    if case == "heartbeat":
        s.clock.received -= 3
    if case == "wrong_vehicle":
        s.heartbeat["type"] = 6
    if case == "armed":
        s.heartbeat["base_mode"] |= 128
    if case == "no_clock":
        s.pilot.arrivals["clock"] -= 2
    if case == "disabled":
        s.desk.screen["enabled"] = False
    if case == "motion":
        s.pilot.busy, s.pilot.phase = True, "Moving"
    if case == "owner":
        s.desk.owner = object()
    if case == "mission":
        s.desk.missions = SimpleNamespace(busy=True)
    if case == "offline":
        s.pilot.latest["vehicle"]["connected"] = False
    if case == "frame":
        s.pilot.last_frame -= .45
    s.command(stamp=s.desk.screen["stamp"] + (.2 if case == "future" else 0))
    s.send.assert_not_called()


def test_one_request_at_a_time_no_arm_test_or_mission_races(station):
    s = station
    s.command()
    s.command("STABILIZE", sender=object())
    for action in ("Manual", "Test all", "Forward"):
        s.desk.command(object(), {"action": action, "stamp": s.clock.now})
    s.send.assert_called_once()
    assert not s.desk._can_enter_missions() and s.pilot.events.empty()
    s.desk.command(object(), {"action": "Stop"})
    assert s.pilot.events.get_nowait() == "Stop"


def test_controller_can_change_mode_while_armed_but_observer_and_held_sticks_cannot(station):
    s = station
    s.desk.owner = s.client
    s.pilot.busy, s.pilot.manual, s.pilot.phase = True, True, "Manual"
    s.pilot.latest["vehicle"]["armed"] = True
    s.heartbeat["base_mode"] |= 128
    s.update()
    s.command(sender=object())
    s.pilot.sticks = (.3, 0., .5, 0.)
    s.command()
    s.send.assert_not_called()
    s.pilot.sticks = NEUTRAL
    s.command()
    s.send.assert_called_once()
    s.desk.command(s.client, dict(action="sticks", stamp=s.clock.now, axes=[1., 0., 0., 0.]))
    assert s.pilot.sticks == NEUTRAL
    s.update()
    s.desk.command(s.client, dict(action="sticks", stamp=s.clock.now, axes=[0.]*4))
    assert s.pilot.last_input == s.clock.now
    s.desk.command(object(), dict(action="Stop"))
    assert s.pilot.events.get_nowait() == "Stop"


@pytest.mark.parametrize("kwargs", [dict(result=4), dict(transport=7), dict(system_id=1), dict(component_id=2),
                                    dict(message_name="OTHER"), dict(fields_json='{"command":400,"result":0}'),
                                    dict(fields_json="{"), dict(fields_json="[]"), dict(result=False)])
def test_rejected_missing_or_malformed_ack_never_fakes_a_change(station, kwargs):
    s = station
    s.command()
    s.ack(**kwargs)
    row = s.update()
    assert not row["mode_pending"] and "ALT_HOLD" in row["mode_error"]
    assert row["flight_mode"] == "MANUAL" and not row["armed"] and not row["missions_allowed"]


@pytest.mark.parametrize("accepted", [True, False])
def test_timeout_and_late_replies_cannot_complete_another_request(station, accepted):
    s = station
    s.command()
    _, late, old = s.send.call_args.args
    if accepted:
        s.ack()
    s.clock.received = s.clock.now + 4
    row = s.update(4.1)
    assert not row["mode_pending"] and "ALT_HOLD" in row["mode_error"]
    s.command("ACRO")
    late(7, None, old)
    assert s.update()["mode_pending"] == "ACRO"
    s.ack()
    s.clock.received = s.clock.now
    s.heartbeat["custom_mode"] = 1
    assert s.update()["flight_mode"] == "ACRO"
    assert not s.desk.screen["mode_error"]


def test_missing_custom_mode_flag_and_unknown_telemetry_are_not_flight_modes(station):
    s = station
    s.heartbeat["base_mode"] &= ~1
    assert s.update()["flight_mode"] is None
    s.command()
    s.send.assert_not_called()


def test_dispatch_failure_and_outdated_requests_allow_fresh_retry(station):
    s = station
    stamp = s.clock.now
    s.send.side_effect = RuntimeError("SDK unavailable")
    s.command()
    row = s.update()
    assert row["mode_error"] and not row["mode_pending"] and row["flight_mode"] == "MANUAL"
    s.send.side_effect = None
    s.command(stamp=stamp)
    s.send.assert_called_once()
    s.command()
    assert s.send.call_count == 2


def test_prior_stop_has_priority_over_mode_request(station):
    station.desk.command(station.client, {"action": "Stop"})
    station.command()
    station.send.assert_not_called()


def test_mode_picker_matches_the_allowed_ardusub_modes():
    from html.parser import HTMLParser

    modes = []

    class Controls(HTMLParser):
        def handle_starttag(self, tag, attrs):
            attributes = dict(attrs)
            if tag == "input" and attributes.get("name") == "flight":
                assert attributes["type"] == "radio"
                modes.append(attributes["value"])

    Controls().feed((viser_app.STATIC / "index.html").read_text())
    assert sorted(modes) == sorted(ARDUSUB_MODE_FALLBACKS)
