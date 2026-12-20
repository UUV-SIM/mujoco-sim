"""Exercise recording selection against a real small MuJoCo trace."""
import hashlib
import json
from types import SimpleNamespace
import time
from unittest.mock import Mock

import pytest

from uuv_mujoco.subsea.record import Recorder, Replay
from uuv_mujoco.subsea.scene import SceneConfig
from uuv_mujoco.subsea.session import Session
from uuv_mujoco.viser_app import Console, replay_console


@pytest.fixture
def desk(tmp_path):
    config = SceneConfig(cad=False, tool="none", fixture="survey")
    live = Session(config, None)
    with Recorder(tmp_path / "trace") as rec:
        for timestamp in (0., 1., 2.):
            live.data.time = timestamp
            rec.sample(live.mission)
        rec.finish({"pass": True})
    replay = Replay(tmp_path / "trace")
    for key, camera in (("chase", "chase"), ("valve", "valve_cam")):
        folder = tmp_path / key
        folder.mkdir()
        video = b"local synthetic clip"
        (folder / "video.mp4").write_bytes(video)
        metadata = {"renderer": "rtx", "file": "video.mp4", "sha256": hashlib.sha256(video).hexdigest(),
                        "scene_sha256": replay.scene.digest, "trace_sha256": replay.manifest["trace_sha256"],
                        "sensor": camera, "water": "dark", "lamps": False, "start_s": 0., "end_sample_s": 1.,
                        "fps": 2, "frames": 3, "width": 64, "height": 64}
        (folder / "render.json").write_text(json.dumps(metadata))
    pilot = Mock(run_id="live", last_frame=time.monotonic(), phase="Ready", busy=False, recording=False,
                 latest={"vehicle": {"connected": True, "armed": False}})
    pilot.events.empty.return_value = pilot.fresh.return_value = True
    station = Console(pilot, 0, viewer_mode="none", reference=tmp_path, water="clear")
    station.simulation = SimpleNamespace(generation=1, scene=live.scene)
    station.clients.add(object())
    yield station
    if station.visual:
        station.visual.close()
    live.close()


def action(desk, name, **kwargs):
    source = desk.replay or desk.simulation
    stamp = time.monotonic()
    desk.pilot.last_frame = stamp
    row = dict(stamp=stamp, visual_v1={"seq": 1})
    desk.samples.append(row)
    desk.screen = row
    client = next(iter(desk.clients))
    packet = dict(action=name, run=(desk.replay or desk.pilot).run_id, stamp=stamp, seq=1,
                  generation=source.generation, command_id=desk.last_command.get(client, 0)+1)
    desk.command(client, packet | kwargs)


def test_switch_preserves_live_session_and_optics(desk):
    live = desk.simulation
    for key, sensor in (("chase", "chase"), ("valve", "valve_cam")):
        action(desk, "replay_open", source=key)
        clip = desk.replay.clip
        assert desk.simulation is live and desk.replay.generation != live.generation
        assert (clip.sensor, clip.water, clip.lamps) == (sensor, "dark", False)
        action(desk, "replay_exit")
        assert desk.replay is None and desk.simulation is live and desk.water == "clear"
        assert not desk.pilot.busy and not desk.pilot.latest["vehicle"]["armed"]


def test_reject_invalid_or_active_switch_without_losing_live(desk):
    live = desk.simulation
    action(desk, "replay_open", source="invalid")
    assert desk.replay is None
    (desk.reference / "chase" / "video.mp4").write_bytes(b"corrupt")
    action(desk, "replay_open", source="chase")
    assert desk.setup_error and desk.simulation is live and desk.replay is None
    desk.pilot.busy = True
    action(desk, "replay_open", source="valve")
    assert desk.simulation is live and desk.replay is None


def test_owner_generation_and_camera_are_enforced(desk):
    desk.owner = object()
    action(desk, "replay_open", source="chase")
    assert desk.replay is None
    desk.owner = None
    action(desk, "replay_open", source="chase", generation=0)
    assert desk.replay is None
    action(desk, "replay_open", source="chase")
    action(desk, "optics", camera="observer", water="clear", lamps=True)
    assert desk.replay.clip.sensor == "chase" and desk.replay.clip.water == "dark"
    desk.clients.add(object())
    action(desk, "replay_exit")
    assert desk.replay is not None


def test_clip_seek_reset_and_end(desk):
    action(desk, "replay_open", source="chase")
    replay = desk.replay
    action(desk, "replay_seek", value=1.1)
    assert replay.position == 0.
    action(desk, "replay_seek", value=1.)
    assert replay.position == 1.
    action(desk, "replay_play", value=True)
    assert replay.position == 0.
    replay.sample(replay.wall + 1.5)
    assert not replay.playing and replay.session.time == 1.


def test_reference_disabled_for_trace_or_no_camera(desk):
    trace = replay_console(desk.reference / "trace", 0, "none", reference=desk.reference)
    assert trace.reference is None
    disabled = Console(desk.pilot, 0, no_camera=True, reference=desk.reference)
    assert disabled.reference is None
    disabled._open_recording("chase")
    assert disabled.replay is None
