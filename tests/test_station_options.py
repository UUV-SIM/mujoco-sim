"""Runtime options and read-only display choices stay tied to their original samples."""
import asyncio
from io import BytesIO
import json
from threading import Event
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from uuv_mujoco.pilot import Options
from uuv_mujoco.station_replay import Playback
from uuv_mujoco.station_setup import LOADOUT, Setup, current_echo
from uuv_mujoco.station_visual import VisualFeed
from uuv_mujoco.subsea.echo import EchoConfig


def change(setup, **options):
    return setup.reconfigure({k: getattr(setup, k) for k in LOADOUT}, {}, options, Options())[0]


def test_explicit_environment_preserves_unspecified_values_and_survives_wire():
    original = Setup(sonar="echo", echo_tilt_deg=20, current=(.2, .3, 0.))
    updated = change(original, current=[-3., .1, 3.], echo_range_m=150., echo_hz=5.)
    assert updated == Setup.parse(updated.wire()) == change(updated)
    assert updated.echo_tilt_deg == 20 and updated.scene_config().current == (-3., .1, 3.)
    row = {"generation": 1, "sensor_seq": [None]*4}
    updated.panel(Mock(fresh=lambda key: False), row)
    assert row["runtime_options"]["echo_range_m"] == 150.
    assert row["runtime_options"]["echo_hz"] == 5.
    assert row["runtime_options"]["current"] == [-3., .1, 3.]
    assert change(updated, echo_hz=2.).echo_range_m == 150.


@pytest.mark.parametrize("options", [
    {"current": [0, False, 0]}, {"current": [0, 0, 3.001]}, {"current": [0, 0]},
    {"current": [0., 0., np.nan]}, {"echo_hz": 0}, {"echo_hz": 25.01}, {"echo_hz": True},
    {"echo_range_m": .2}, {"echo_range_m": 201.}, {"echo_hz": 5., "echo_range_m": 151.},
])
def test_bad_runtime_never_reaches_a_solver(options):
    with pytest.raises(ValueError):
        change(Setup(sonar="echo"), **options)


@pytest.mark.parametrize("sonar", ["off", "ping360"])
def test_disabled_echo_cannot_take_imager_options(sonar):
    with pytest.raises(ValueError):
        change(Setup(sonar=sonar), echo_hz=5.)


def test_slow_echo_uses_its_own_clock_without_relaxing_causality():
    packet = dict(seq=0, epoch=1, valid=True, capture_s=.1, wave_return_s=.13, arrival_s=.14,
                  jpeg="jpeg", profile={"hz": 1.})
    clock = dict(epoch=1, sim_ns=900000000)
    pilot = SimpleNamespace(fresh=lambda key: True, latest=dict(echo=packet, clock=clock))
    assert current_echo(pilot) is packet
    for invalid in (dict(epoch=2), dict(arrival_s=.12), dict(arrival_s=.95), dict(profile={"hz": 5.}),
                    dict(profile={"hz": 0}), dict(profile={"hz": True})):
        pilot.latest["echo"] = packet | invalid
        assert current_echo(pilot) is None
    pilot.latest["echo"] = packet
    clock["sim_ns"] = 2100000001
    assert current_echo(pilot) is None


def test_recorded_profile_rate_and_solved_grip(tmp_path):
    from uuv_mujoco.subsea.record import Recorder
    from uuv_mujoco.subsea.session import Session

    profile = EchoConfig(range_m=42., hz=3., mode="far", beams=8, bins=16, elevation_samples=1)
    cfg = Setup(tool="gripper", sonar="echo", cad=False).scene_config()
    s = Session(cfg, profile, engine="newton-mujoco")
    try:
        finger = s.model.geom("jaw_left_finger").id
        s.arm.contact_samples = lambda: iter([(finger, 0, None, None, 3.), (0, 1, None, None, 7.)])
        with Recorder(tmp_path / "trace", save_echo=True) as rec:
            for stamp in (1., 3., 5.):
                s.data.time = stamp
                rec.sample(s.mission)
            rec.ping(s.mission.echo.latest, 1.)
            rec.finish({"pass": False})
    finally:
        s.close()
    replay = Playback(tmp_path / "trace")
    assert (replay.setup.echo_range_m, replay.setup.echo_hz) == (42., 3.)
    assert replay.latest["echo"]["profile"]["bins"] == 16
    assert replay.latest["tool"]["grip_n"] == 3.
    now = replay.wall
    replay.control("replay_play", True, now)
    replay.control("replay_rate", .25, now + 1.)
    panel = replay.panel(now + 3., False)["playback"]
    assert panel["position"] == pytest.approx(2.5) and panel["rate"] == .25
    for invalid in (True, "2", 3, np.nan):
        replay.control("replay_rate", invalid, now + 3.1)
        assert replay.rate == .25 and replay.wall == now + 3.
    replay.control("replay_rate", 2., now + 3.)
    replay.sample(now + 5.)
    assert not replay.playing and replay.position == replay.end


@pytest.fixture
def feed():
    stream = VisualFeed("sample", SimpleNamespace(ncam=0, nq=0, nu=0))
    stream.water = "clear"
    try:
        yield stream
    finally:
        stream.close()


def test_stale_frames_are_refused_without_rendering(feed):
    frame = np.array([.1, 0])
    assert feed.publish(1, frame, time.monotonic() - 1.) == []

    src = feed.publish(2, frame, time.monotonic())[0]["src"]
    stamp, pose, paths, publication = feed.snapshots[2]
    feed.snapshots[2] = stamp - 1., pose, paths, publication
    assert asyncio.run(feed.get(src)) is None
    assert not feed.jobs


def test_camera_parameters_are_per_request_and_cached_with_the_frame(feed):
    calls = []

    def capture(frame, camera, *, water, lamps):
        calls.append((water, lamps))
        pixels = np.zeros((2, 2))
        return dict(wet=b"wet", raw=dict(spec=dict(water=water, lamps=lamps),
                                         rgb=pixels, depth_m=pixels, wet=pixels))

    async def check():
        feed.capture = capture
        _, wet, depth = feed.publish(1, np.array([.1, 0]), time.monotonic())
        src = wet["src"]
        for suffix in ("&water=bad", "&lamps=false", "&water=dark&water=clear", "&lamps=0&lamps=1",
                       "&seq=1", "&water=clear&xyz=0", "&lamps=0&", "&water="):
            assert await feed.get(src + suffix) is None
        assert not calls
        assert await feed.get(src) == b"wet"
        assert await feed.get(src+"&water=dark&lamps=0") == b"wet"
        raw = await feed.get(depth["raw_src"]+"&lamps=0&water=dark")
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            assert json.loads(str(data["spec"])) == {"water": "dark", "lamps": False}
        assert await feed.get(src+"&water=clear&lamps=1") == b"wet"
        assert calls == [("clear", True), ("dark", False)] and feed.water == "clear"

    asyncio.run(check())


def test_camera_option_changes_keep_backpressure_and_reject_retired_frames(feed):
    gate = Event()

    def capture(*args, **kwargs):
        gate.wait(1.)
        return {"wet": b"retired"}

    async def check():
        feed.capture = capture
        src = feed.publish(1, np.array([.1, 0]), time.monotonic())[1]["src"]
        requests = [asyncio.create_task(feed.get(src+"&water="+water)) for water in ("clear", "dark")]
        await asyncio.sleep(0)
        try:
            assert len(feed.jobs) == 2
            assert await feed.get(src+"&water=coastal") is None
            feed.publish(1, np.array([.2, 0]), time.monotonic())
        finally:
            gate.set()
        assert await asyncio.gather(*requests) == [None, None]

    asyncio.run(check())
