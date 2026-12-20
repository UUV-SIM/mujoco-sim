"""Exercise capture, return, delivery and the live station frame identity."""
from base64 import b64encode
from io import BytesIO
import json
from types import SimpleNamespace

import mujoco
import pytest
from PIL import Image

from uuv_mujoco.bridge.assembly_observations import AssemblyObservations
from uuv_mujoco.pilot import Pilot, ROOT
from uuv_mujoco.station_setup import Setup
from uuv_mujoco.viser_app import Console


@pytest.fixture
def image_stream():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
        <body pos="0 0 0.1"><freejoint/><geom size=".1" group="4"/>
        <site name="echo_site" pos=".2 0 0"/></body></worldbody></mujoco>""")
    data = mujoco.MjData(model)
    packets = []
    owner = SimpleNamespace(_water_surface_z=.2)
    observer = AssemblyObservations(model, Setup(sonar="echo"), None,
                                    lambda name, row: packets.append(row), owner=owner)
    try:
        yield observer, data, owner, packets
    finally:
        observer.close()


def test_waterline_and_causal_delivery_are_frozen_at_capture(image_stream):
    observer, data, owner, packets = image_stream
    observer.publish(data, 0)
    owner._water_surface_z = -.1
    data.qpos[2] = 2.
    observer.job.result(timeout=5)
    data.time = .0199
    observer.publish(data, 0)
    assert not packets
    data.time = .025
    observer.publish(data, 0)
    first, = packets
    assert first["seq"] == 0 and first["valid"] and first["capture_s"] == 0.
    assert first["wave_return_s"] == pytest.approx(20 / 1500)
    assert first["arrival_s"] == .025 and first["jpeg"]
    data.time = .20
    observer.publish(data, 1)
    observer.job.result(timeout=5)
    data.time = .22
    observer.publish(data, 1)
    assert packets[1]["valid"] is False and packets[1]["jpeg"] is None


def test_dynamic_surface_uses_the_site_and_drops_expired_or_rewound_samples(image_stream):
    observer, data, owner, packets = image_stream
    calls = []
    owner._surface_height_sampler = lambda pos, t: calls.append((pos.copy(), t)) or .5
    observer.publish(data, 0)
    observer.job.result(timeout=5)
    assert calls[0][0] == pytest.approx([.2, 0, .1])
    data.time = .21
    observer.publish(data, 0)
    assert not packets
    observer.job.result(timeout=5)
    data.time = .24
    observer.publish(data, 0)
    assert packets[0]["lost"] == 1 and packets[0]["capture_s"] == .21
    data.time = .4
    observer.publish(data, 1)
    data.time = 0.
    observer.publish(data, 1)
    observer.job.result(timeout=5)
    data.time = .02
    observer.publish(data, 1)
    assert [p["capture_s"] for p in packets] == [.21, 0.]
    assert [p["epoch"] for p in packets] == [0, 1]


def sample(key, **fields):
    return SimpleNamespace(key_expr=ROOT + key,
                           payload=SimpleNamespace(to_bytes=lambda: json.dumps(fields).encode()))


def test_duplicates_out_of_order_and_prior_epochs_cannot_refresh_the_pilot():
    pilot = Pilot(None, None, None, None)
    pilot.receive(sample("clock", seq=0, epoch=0, sim_ns=50000000))
    pilot.receive(sample("echo", seq=3, epoch=0, capture_s=.01))
    pilot.arrivals["echo"] = -1.
    for seq in (3, 0, True, None, -1, 3.5):
        pilot.receive(sample("echo", seq=seq, epoch=0, capture_s=.0))
    assert pilot.latest["echo"]["seq"] == 3 and not pilot.fresh("echo")
    pilot.receive(sample("echo", seq=5, epoch=0, capture_s=.03))
    assert pilot.lost["echo"] == 1
    pilot.receive(sample("clock", seq=1, epoch=1, sim_ns=0))
    pilot.receive(sample("echo", seq=6, epoch=0, capture_s=.04))
    assert not pilot.fresh("echo")


def test_live_echo_api_uses_the_requested_generation_and_delivered_valid_packet():
    picture = BytesIO()
    Image.new("RGB", (1, 1)).save(picture, "JPEG")
    packet = dict(seq=4, valid=True, capture_s=.2, arrival_s=.22, wave_return_s=.213,
                  jpeg=b64encode(picture.getvalue()).decode(), epoch=0)
    pilot = SimpleNamespace(fresh=lambda name: name in ("echo", "clock"),
                            latest={"echo": packet, "clock": {"epoch": 0, "sim_ns": 222000000}})
    console = Console(pilot, 24201)
    setup = Setup(sonar="echo")
    console.simulation = SimpleNamespace(setup=setup, generation=3)
    ws = SimpleNamespace(respond=lambda code, body: SimpleNamespace(status_code=code))
    def request(query="run=3&seq=4"):
        return console._request(ws, SimpleNamespace(path="/echo.jpg?" + query,
                                                    headers={"Host": "127.0.0.1:24201"}))

    row = dict(sensor_seq=[None] * 4, generation=3)
    setup.panel(pilot, row)
    assert row["echo"] == dict(run=3, **{k: v for k, v in packet.items() if k != "jpeg"})
    response = request()
    assert response.status_code == 200 and response.body == picture.getvalue()
    assert response.headers["X-UUV-Seq"] == "4" and response.headers["X-UUV-Run"] == "3"
    for query in ("", "run=2&seq=4", "run=3&seq=3", "run=3&seq=5", "run=3&seq=4&seq=4", "seq=4"):
        assert request(query).status_code == 404
    for bad in ({"jpeg": ""}, {"jpeg": "bad="}, {"valid": False}, {"epoch": 1},
                {"arrival_s": .21}, {"arrival_s": .24}, {"wave_return_s": None}, {"capture_s": -1}):
        pilot.latest["echo"] = dict(packet, **bad)
        assert request().status_code == 404
    pilot.latest["echo"] = packet
    console.configuring = True
    assert request().status_code == 404
    console.configuring = None
    pilot.latest["clock"]["sim_ns"] = 1400000000
    assert request().status_code == 404


def test_custom_fan_uses_only_delivered_linear_pixels_and_matching_identity(image_stream):
    import asyncio
    from uuv_mujoco.bridge.assembly_observations import ECHO_STAMP, echo_key
    from uuv_mujoco.station_visual import _jpeg
    from uuv_mujoco.subsea.echo import fan_rgb

    observer, data, _, packets = image_stream
    observer.publish(data, 0)
    observer.job.result(timeout=5)
    key = echo_key("run1")

    def get(topic, *, payload, timeout):
        assert topic == key and 0 < timeout <= .2
        replies = []

        def reply(target, raw):
            assert target == key
            replies.append(SimpleNamespace(ok=SimpleNamespace(payload=SimpleNamespace(to_bytes=lambda: raw))))

        observer.reply_echo(SimpleNamespace(payload=SimpleNamespace(to_bytes=lambda: payload), reply=reply), key)
        return replies

    stamp = ECHO_STAMP.pack(0, 0, 0.)
    assert not get(key, payload=stamp, timeout=.1)
    data.time = .025
    observer.publish(data, 0)
    packet, = packets
    assert packet["profile"] == dict(range_m=10., hz=5., bins=384, beams=192,
                                     fov_deg=120., frequency_khz=700)
    assert "intensity" not in packet
    assert not get(key, payload=ECHO_STAMP.pack(1, 0, 0.), timeout=.1)
    assert not get(key, payload=ECHO_STAMP.pack(0, 1, 0.), timeout=.1)
    assert not get(key, payload=ECHO_STAMP.pack(0, 0, .01), timeout=.1)
    setup = Setup(sonar="echo")
    pilot = SimpleNamespace(run_id="run1", expected_setup=setup, fresh=lambda name: True,
                            latest={"echo": packet, "clock": dict(epoch=0, sim_ns=25000000)},
                            link=SimpleNamespace(get=get))
    console = Console(pilot, 24201)
    console.simulation = SimpleNamespace(setup=setup, generation=1)
    ws = SimpleNamespace(respond=lambda code, body: SimpleNamespace(status_code=code))

    def request(extra):
        return console._request(ws, SimpleNamespace(path="/echo.jpg?run=1&seq=0&" + extra,
                                                    headers={"Host": "127.0.0.1:24201"}))

    frame = observer.delivered_echo
    before = frame.intensity.copy()
    result = asyncio.run(request("gain=18&mono=1&floor=-42"))
    assert result.status_code == 200 and result.headers["X-UUV-Seq"] == "0"
    assert result.body == _jpeg(fan_rgb(frame, width=560, gain_db=18, floor_db=-42, color=False))
    assert (frame.intensity == before).all()
    for bad in ("gain=-19", "gain=31", "gain=nan", "gain=1&gain=2", "mono=2", "floor=0", "extra=1"):
        assert request(bad).status_code == 404
    observer.delivered_echo = None
    assert asyncio.run(request("gain=18")).status_code == 404


def test_grip_is_sum_of_solved_finger_contacts_only():
    from uuv_mujoco.bridge.assembly_observations import jaw_normal_sum

    contacts = [(1, 3, None, None, 3.), (4, 2, None, None, 5.), (3, 4, None, None, 50.)]
    arm = SimpleNamespace(_finger={1: 0, 2: 1}, solved_contacts=lambda data: iter(contacts))
    assert jaw_normal_sum(arm, None) == 8.


def test_paused_replay_keeps_last_of_overlapping_custom_requests(image_stream):
    import asyncio
    from uuv_mujoco.station_visual import _jpeg
    from uuv_mujoco.subsea.echo import fan_rgb

    observer, data, _, packets = image_stream
    observer.publish(data, 0)
    observer.job.result(timeout=5)
    data.time = .025
    observer.publish(data, 0)
    frame = observer.delivered_echo
    console = Console(None, 24201)
    console.replay = SimpleNamespace(
        generation=1, setup=Setup(sonar="echo"), session=SimpleNamespace(ping=frame),
        latest={"echo": packets[0], "clock": dict(epoch=0, sim_ns=25000000)}, fresh=lambda name: True)
    ws = SimpleNamespace(respond=lambda code, body: SimpleNamespace(status_code=code))

    async def burst():
        return await asyncio.gather(*(console._request(ws, SimpleNamespace(
            path="/echo.jpg?run=1&seq=0&gain=12" + options, headers={"Host": "127.0.0.1:24201"}))
            for options in ("&mono=0", "&floor=-42&mono=0", "&floor=-42&mono=1")))

    result = asyncio.run(burst())[-1]
    assert result.status_code == 200
    assert result.body == _jpeg(fan_rgb(frame, width=560, gain_db=12, floor_db=-42, color=False))


def test_abandoned_image_request_cancels_handshake_before_second_eof():
    import asyncio
    from websockets.protocol import State

    request = SimpleNamespace(path="/echo.jpg?run=1&seq=0&gain=12")
    assert Console._check_response(SimpleNamespace(state=State.CONNECTING), request, None) is None
    with pytest.raises(asyncio.CancelledError):
        Console._check_response(SimpleNamespace(state=State.CLOSED), request, None)


@pytest.mark.parametrize("span,hz", [(150., 5.), (30., 25.), (75., 10.), (149.99, 5.), (200., 3.75)])
@pytest.mark.parametrize("tick_s", [.0025, .01])
def test_first_return_tick_at_period_limit_reaches_station(image_stream, span, hz, tick_s):
    from uuv_mujoco.station_setup import current_echo

    base, data, owner, packets = image_stream
    setup = Setup(sonar="echo", echo_range_m=span, echo_hz=hz)
    owner.sensor_dt = tick_s
    observer = AssemblyObservations(base.model, setup, None,
                                    lambda name, row: packets.append(row), owner=owner)
    try:
        for tick in range(round(4 / hz / owner.sensor_dt) + 1):
            data.time = tick * owner.sensor_dt
            observer.publish(data, len(packets))
            if observer.job is not None:
                observer.job.result(timeout=5)
        assert len(packets) >= 3 and observer.lost == 0
        for i, packet in enumerate(packets):
            assert packet["seq"] == i and packet["epoch"] == 0
            assert packet["capture_s"] < packet["wave_return_s"] <= packet["arrival_s"]
            assert packet["arrival_s"] - packet["wave_return_s"] < owner.sensor_dt
            clock = dict(epoch=0, sim_ns=round(packet["arrival_s"] * 1e9))
            pilot = SimpleNamespace(fresh=lambda name: True, latest=dict(echo=packet, clock=clock))
            assert current_echo(pilot) is packet
    finally:
        observer.close()


def test_computation_missing_first_return_at_period_limit_expires(image_stream):
    from concurrent.futures import Future

    base, data, owner, packets = image_stream
    setup = Setup(sonar="echo", echo_range_m=150., echo_hz=5.)
    observer = AssemblyObservations(base.model, setup, None,
                                    lambda name, row: packets.append(row), owner=owner)
    try:
        observer.publish(data, 0)
        packet = observer.job.result(timeout=5)
        observer.job = Future()
        data.time = .2
        observer.publish(data, 0)
        observer.job.set_result(packet)
        data.time = .2025
        observer.publish(data, 0)
        assert not packets and observer.lost == 1
        assert observer.delivered_echo is None
    finally:
        observer.close()
