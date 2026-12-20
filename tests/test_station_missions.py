"""Mission gateway access and isolation from pilot commands."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from uuv_mujoco import viser_app as station

pytest.importorskip("websockets")


@pytest.fixture
def desk(monkeypatch):
    monkeypatch.setattr(station, "find_spec", lambda _: object())
    monkeypatch.setattr(station.time, "monotonic", lambda: 100.)
    pilot = Mock(phase="Ready", busy=False, last_frame=99.9,
                 latest={"vehicle": {"connected": True, "armed": False}})
    pilot.fresh.return_value = True
    console = station.Console(pilot, 8765)
    console.screen = {"online": True, "armed": False, "enabled": True}
    return console


def request(console, path, *, websocket=False, host="127.0.0.1:8765", origin=None):
    headers = {"Host": host}
    if websocket:
        headers.update(Upgrade="websocket", Origin=origin or f"http://{host}")
    ws = SimpleNamespace(respond=lambda code, body: SimpleNamespace(status_code=code, body=body))
    return console._request(ws, SimpleNamespace(path=path, headers=headers))


@pytest.mark.parametrize("path", ["/missions", "/missions/"])
def test_old_bookmarks_lead_to_the_only_control_page(desk, path):
    response = request(desk, path)
    assert response.status_code == 303 and response.headers["Location"] == "/"
    assert not desk.missions.busy


@pytest.mark.parametrize("path", ["/missions/station.css", "/missions/station.js", "/missions/fan.js"])
def test_retired_live_assets_cannot_open_a_parallel_plant(desk, path):
    assert request(desk, path).status_code == 404


@pytest.mark.parametrize("path", ["/missions/control", "/missions/rgb", "/missions/echo", "/missions/scene"])
def test_no_independent_mission_socket_even_for_local_clients(desk, path):
    assert request(desk, path, websocket=True).status_code == 403
    assert request(desk, path, websocket=True, origin="http://example.org").status_code == 403
    assert request(desk, path, websocket=True, host="example.org").status_code == 403


@pytest.mark.parametrize("path", ["/missions/unknown", "/missions/../pilot.py", "/missions/%2e%2e/pilot.py"])
def test_unknown_mission_paths_are_rejected(desk, path):
    assert request(desk, path).status_code == 404
    assert request(desk, path, websocket=True).status_code == 403


def test_calibration_and_pilot_routes_remain_available(desk):
    assert request(desk, "/calibration").status_code == 200
    assert request(desk, "/control", websocket=True) is None


@pytest.mark.parametrize("offline,installed", [(True, True), (False, False)])
def test_guidance_requires_a_live_pilot_but_no_external_viewer(monkeypatch, offline, installed):
    monkeypatch.setattr(station, "find_spec", lambda _: object() if installed else None)
    console = station.Console(None, 8765, offline=offline)
    assert request(console, "/missions/").status_code == (404 if offline else 303)
    assert request(console, "/missions/control", websocket=True).status_code in (403, 404)


def test_live_map_previews_work_without_the_mission_station(desk):
    desk.has_missions = False
    desk.simulation = Mock()
    assert request(desk, "/maps/pipeline.jpg").headers["Content-Type"] == "image/jpeg"
    assert request(desk, "/maps/../pilot.py").status_code == 404
    assert request(desk, "/maps/unknown.jpg").status_code == 404
    assert not desk.missions.busy


def test_only_an_active_fresh_manual_owner_can_handover(desk):
    assert not desk._can_enter_missions()
    desk.pilot.busy = desk.pilot.manual = True
    desk.pilot.phase = "Manual"
    desk.pilot.latest["vehicle"]["armed"] = True
    assert not desk._can_enter_missions()
    desk.owner = object()
    assert desk._can_enter_missions()
    desk.pilot.phase = "Arming"
    assert not desk._can_enter_missions()
    desk.pilot.phase = "Manual"
    desk.pilot.events.empty.return_value = False
    assert not desk._can_enter_missions()
    desk.pilot.events.empty.return_value = True
    desk.pilot.last_frame = 99.5
    assert not desk._can_enter_missions()
    desk.pilot.last_frame = 99.9
    for value in (None, False):
        desk.pilot.latest["vehicle"]["armed"] = value
        assert not desk._can_enter_missions()
    desk.pilot.latest["vehicle"]["armed"] = True
    desk.pilot.latest["vehicle"]["connected"] = False
    assert not desk._can_enter_missions()
    desk.pilot.latest["vehicle"]["connected"] = True
    desk.pilot.fresh.side_effect = lambda key: key != "clock"
    assert not desk._can_enter_missions()
    desk.pilot.fresh.side_effect = lambda key: key != "vehicle"
    assert not desk._can_enter_missions()


@pytest.mark.parametrize("action", ["Manual", "Test all", "Forward"])
def test_mission_activity_blocks_new_pilot_commands_but_not_stop(desk, action):
    desk.missions = SimpleNamespace(busy=True)
    desk.command(object(), {"action": action, "stamp": 99.9})
    desk.pilot.events.put.assert_not_called()
    assert desk.owner is None
    desk.command(object(), {"action": "Stop"})
    desk.pilot.events.put.assert_called_once_with("Stop")


def test_mission_activity_blocks_inflight_sticks(desk):
    desk.missions = SimpleNamespace(busy=True)
    client = desk.owner = object()
    desk.command(client, {"action": "sticks", "stamp": 99.9, "axes": [1, 0, 0, 0]})
    desk.pilot.steer.assert_not_called()


def test_idle_mission_allows_existing_pilot_commands(desk):
    desk.missions = SimpleNamespace(busy=False)
    client = object()
    desk.command(client, {"action": "Manual", "stamp": 99.9})
    assert desk.owner is client
    desk.pilot.events.put.assert_called_once_with("Manual")
    desk.command(client, {"action": "sticks", "stamp": 99.9, "axes": [1, 0, 0, 0]})
    desk.pilot.steer.assert_called_once()


def test_new_server_advertises_missions_and_serves_only_known_previews(desk):
    assert b'data-missions="enabled"' in request(desk, "/").body
    image = request(desk, "/missions/maps/wind.jpg")
    assert image.status_code == 200 and image.body.startswith(b"\xff\xd8")
    for path in ("maps/other.jpg", "maps/../station.js", "maps/wind.jpg/subpath", "field/timeline.html"):
        assert request(desk, "/missions/" + path).status_code == 404
    assert not desk.missions.busy


def test_disconnect_always_cancels_the_current_control_owner(desk):
    import asyncio
    from unittest.mock import AsyncMock

    ws = desk.owner = AsyncMock()
    desk.missions = SimpleNamespace(busy=True)
    asyncio.run(desk._control(ws))
    assert desk.owner is None and ws not in desk.clients
    desk.pilot.events.put.assert_called_once_with("Stop")
