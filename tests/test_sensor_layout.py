"""Black-box checks for named measurements on the existing observation clock."""
from base64 import b64decode
from contextlib import contextmanager
from io import BytesIO
import json
import math
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image
import pytest

from bridge.assembly_observer import AssemblyObserver
from bridge.sensor_runtime import SensorRuntime
from bridge.zenoh_sensors import SensorPublisher
from uuv_mujoco.sensor_layout import SensorMount, apply_sensor_layout, parse_sensor_layout, sensor_layout_wire


ORIGIN = (0, 0, 0)
I = (1, 0, 0, 0)
DOWN = (0, 1, 0, 0)
YAW = (math.sqrt(.5), 0, 0, math.sqrt(.5))


def build(mounts, sonar="off", dvl=False):
    root = ET.fromstring("""<mujoco><option timestep=".0005"/>
        <worldbody>
        <geom name="bed" type="plane" size="10 10 .1" pos="0 0 -5" rgba="1 0 0 1"/>
        <geom name="wall" type="box" size=".04 .6 .6" pos="1.5 0 -2" rgba="0 1 0 1"/>
        <body name="base_link" pos="0 0 -2">
        <freejoint name="world_joint"/><geom type="sphere" size=".04" mass="1"/>
        <site name="imu_site"/><site name="bar30_site"/>
        <camera name="subsea_cam" xyaxes="0 -1 0 0 0 1"/>
        </body></worldbody></mujoco>""")
    base = root.find("worldbody/body")
    if sonar != "off":
        ET.SubElement(base, "site", name=sonar + "_site")
    if dvl:
        ET.SubElement(base, "site", name="dvl_site", quat="0 1 0 0")
    apply_sensor_layout(base, mounts)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    data.qacc[:] = 0
    return model, data, SimpleNamespace(sensor_mounts=mounts, sonar=sonar, dvl=dvl, seed=83)


@contextmanager
def observer(mounts, **kwargs):
    model, data, setup = build(mounts, **kwargs)
    obs = AssemblyObserver(model, setup, setup.seed)
    try:
        yield obs, data
    finally:
        obs.runtime.shutdown()


def ticks(obs, data, start=0, end=30):
    for step in range(start, end):
        data.time = step / 100
        obs.runtime.publish(data)


@pytest.mark.parametrize("bad", [
    dict(id="a/b"), dict(id="*"), dict(id="ä"), dict(id=""), dict(id="x\n"),
    dict(kind="depth"), dict(role="disabled"), dict(position_m=[0, None, 0]),
    dict(position_m=[False, 0, 0]), dict(position_m=[0, 0, math.nan]),
    dict(quaternion_wxyz=[1, 2]), dict(quaternion_wxyz=[0]*4),
    dict(quaternion_wxyz=[math.inf, 0, 0, 0]), dict(quaternion_wxyz=[2, 0, 0, 0]),
    dict(unknown=True)])
def test_bad_mount(bad):
    row = dict(id="a", kind="imu", position_m=list(ORIGIN), quaternion_wxyz=list(I))
    with pytest.raises(ValueError):
        parse_sensor_layout([dict(row, **bad)])


def test_quaternion_wire_is_idempotent():
    q = [0.5358449343659417, 0.5337779430069541, 0.37608344041623665, 0.5352686799340227]
    for scale in (1, 1.0000001):
        row = dict(id="a", kind="imu", position_m=list(ORIGIN), quaternion_wxyz=[v*scale for v in q])
        mounts = parse_sensor_layout([row])
        assert parse_sensor_layout(sensor_layout_wire(mounts)) == mounts


def test_roundtrip_and_missing_primary_atomic():
    a = SensorMount("main", "imu", (1, 2, 3), YAW, "primary")
    b = SensorMount("b", "dvl", ORIGIN, DOWN, "primary")
    wire = sensor_layout_wire((a, b))
    assert parse_sensor_layout(json.loads(json.dumps(wire))) == (a, b)
    wire[0]["position_m"][0] = 99
    assert a.position_m[0] == 1
    with pytest.raises(ValueError, match="Duplicate sensor id"):
        parse_sensor_layout((a, a))
    with pytest.raises(ValueError, match="Duplicate primary"):
        parse_sensor_layout((a, SensorMount("c", "imu", ORIGIN, I, "primary")))
    base = ET.fromstring('<body><site name="imu_site"/></body>')
    before = ET.tostring(base)
    apply_sensor_layout(base, ())
    with pytest.raises(ValueError, match="disabled"):
        apply_sensor_layout(base, (a, b))
    assert before == ET.tostring(base)


def test_moving_imu_pressure_and_factory_delivery():
    mounts = (SensorMount("cpu", "imu", ORIGIN, YAW, "primary"),
              SensorMount("tip", "imu", (1, 0, 0), YAW),
              SensorMount("bar", "bar30", (0, 0, -.5), I, "primary"),
              SensorMount("deck", "bar30", (0, 0, .5), I))
    with observer(mounts) as (obs, data):
        data.qvel[3:6] = [1, 0, 2]
        data.qacc[5] = 3
        ticks(obs, data)
        named = obs.named_samples
        assert set(named) == {"cpu", "tip", "bar", "deck"}
        tip = named["tip"]["values"]
        np.testing.assert_allclose(tip["gyro_rad_s"], [0, -1, 2], atol=.05)
        # Compare the complete noisy sequence against a model given the analytic
        # device-frame force, including alpha cross r and omega cross (omega cross r).
        from bridge.imu_sensor_model import ImuSensorModel
        reference = ImuSensorModel(obs.runtime._imu_sensor_model_config)
        reference.reset(obs.mounted.devices[0].seed)
        samples = {i/100: reference.sample(YAW, [0, -1, 2], [3, 4, 11.81], sample_time_s=i/100)
                   for i in range(30)}
        for packet in obs.packets["sensor_tip"]:
            expected = samples[packet["capture_s"]]
            np.testing.assert_allclose(packet["values"]["accel_m_s2"], expected.linear_acceleration_mps2,
                                       atol=1.e-10)
        mean = np.mean([p["values"]["accel_m_s2"] for p in obs.packets["sensor_tip"]], axis=0)
        np.testing.assert_allclose(mean, [3, 4, 11.81], atol=.25)
        assert named["cpu"]["values"]["gyro_rad_s"] == obs.packets["imu"][-1]["gyro_rad_s"]
        np.testing.assert_allclose(named["cpu"]["values"]["gyro_rad_s"], [0, -1, 2], atol=.05)
        delta = named["bar"]["values"]["pressure_pa"] - named["deck"]["values"]["pressure_pa"]
        assert 9500 < delta < 10500
        for key, row in named.items():
            assert row["capture_s"] <= row["arrival_s"] <= row["delivered_s"] <= data.time + 1.e-9
            assert row["valid"] and row["units"] and row["frame"]
            assert obs.packets["sensor_" + key][-1] == row
        json.dumps(named, allow_nan=False)


def test_dvl_four_beam_lock_orientation_and_velocity():
    mounts = (SensorMount("down", "dvl", (0, 0, -.2), DOWN),
              SensorMount("up", "dvl", (0, 0, .2), I),
              SensorMount("side", "dvl", (0, .25, -.2), (0, YAW[0], YAW[0], 0)))
    with observer(mounts) as (obs, data):
        data.qvel[:6] = [1, 0, 0, 0, 0, 1]
        ticks(obs, data, end=60)
        assert "dvl" not in obs.measurements
        down, up, side = (obs.named_samples[k] for k in ("down", "up", "side"))
        assert down["valid"] and not up["valid"] and side["valid"]
        assert up["values"]["velocity_frd_m_s"] is None
        assert up["values"]["beam_ranges_m"] == [None]*4
        assert min(down["values"]["beam_ranges_m"]) > 2.8
        assert down["values"]["altitude_m"] == pytest.approx(2.8, abs=.08)
        assert side["values"]["velocity_frd_m_s"] == pytest.approx([0, .75, 0], abs=.05)
        data.qpos[2] = 1
        ticks(obs, data, 60, 120)
        assert not obs.named_samples["down"]["valid"]


def test_rewind_and_same_clock_reset_retire_pending_packets():
    mounts = (SensorMount("a", "bar30", ORIGIN, I), SensorMount("b", "bar30", ORIGIN, I))
    with observer(mounts) as (obs, data):
        ticks(obs, data, 100, 121)
        old = obs.named_samples["a"]
        assert old["values"] != obs.named_samples["b"]["values"]
        data.qpos[2] = -4
        ticks(obs, data, 0, 21)
        new = obs.named_samples["a"]
        assert new["epoch"] == old["epoch"] + 1 and new["seq"] > old["seq"]
        assert new["values"]["pressure_pa"] > old["values"]["pressure_pa"] + 18000
        assert all(p["epoch"] == 1 for p in obs.packets["sensor_a"])
        obs.runtime.reset_odometry(scene_reset=True)
        assert not obs.named_samples
        ticks(obs, data, 21, 42)
        assert all(p["capture_s"] >= .21 and p["epoch"] == 1 and p["generation"] == 2 for p in obs.packets["sensor_a"])
    with observer(mounts[::-1]) as (obs, data):
        ticks(obs, data, 100, 121)
        assert obs.named_samples["a"] == old


def test_echo_and_ping_wet_dry_and_delayed_return():
    mounts = tuple(SensorMount(kind + suffix, kind, (.1, 0, height), I)
                   for kind in ("ping360", "echo") for suffix, height in (("wet", 0), ("dry", 3)))
    with observer(mounts) as (obs, data):
        ticks(obs, data, end=1)
        assert "echowet" not in obs.named_samples
        ticks(obs, data, 1, 6)
        assert max(obs.named_samples["ping360wet"]["values"]["profile"]) > 0
        assert not obs.named_samples["ping360dry"]["valid"]
        echo = obs.named_samples["echowet"]
        assert echo["arrival_s"] >= echo["capture_s"] + .02
        assert b64decode(echo["values"]["jpeg"]).startswith(b"\xff\xd8")
        assert not obs.named_samples["echodry"]["valid"]


@pytest.mark.skipif(not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"),
                    reason="requires an offscreen GL context")
def test_camera_extrinsics_and_frames():
    mounts = (SensorMount("bottom", "camera", (0, 0, -.2), I, "primary"),
              SensorMount("top", "camera", (0, 0, .2), DOWN))
    with observer(mounts) as (obs, data):
        assert data.camera("subsea_cam").xpos[2] == pytest.approx(-2.2)
        assert data.camera("sensor_top").xmat[8] == pytest.approx(-1.)
        ticks(obs, data, end=5)
        frames = [np.asarray(Image.open(BytesIO(b64decode(obs.named_samples[k]["values"]["jpeg"]))))
                  for k in ("bottom", "top")]
        assert frames[0].shape == (180, 320, 3)
        assert frames[0][:, :, 0].mean() > frames[1][:, :, 0].mean() + 10


def test_live_wire_uses_named_topics_without_replacing_primary(monkeypatch):
    session = MagicMock()
    pubs = {}
    session.declare_publisher.side_effect = lambda key: pubs.setdefault(key, MagicMock())
    monkeypatch.setitem(sys.modules, "zenoh", SimpleNamespace(Config=MagicMock, open=lambda _: session))
    monkeypatch.setenv("UUV_RUN_ID", "unit")
    model, data, setup = build([SensorMount("probe", "bar30", (0, 0, -.5), I)])
    owner = SensorRuntime(model, lambda *_: None, sensor_hz=100., enable_ping360=False, enable_dvl=False)
    try:
        owner.native_sensors = SensorPublisher(owner, 17447, setup=setup)
        wire = owner.native_sensors
        wire.runtime_info = {}
        wire.live = SimpleNamespace(plant=SimpleNamespace(measurements={}), status=lambda: {})
        for step in range(30):
            data.time = step / 100
            owner.publish(data)
        packets = [json.loads(call.args[0]) for call in pubs["uuv/bluerov2/sensor_probe"].put.call_args_list]
        assert len(packets) >= 2 and [p["seq"] for p in packets] == list(range(len(packets)))
        assert all(p["id"] == "probe" and p["run"] == "unit" for p in packets)
        assert pubs["uuv/bluerov2/bar30"].put.called
        assert packets[-1] == owner.native_sensors.named_samples["probe"]
        assert wire.live.plant.measurements["sensor_probe"] == packets[-1]
        data.time = 0.
        owner.publish(data)
        assert "sensor_probe" not in wire.live.plant.measurements
        assert not wire.named_samples
    finally:
        owner.shutdown()


def test_primary_imu_model_rotates_back_for_feedback():
    with observer([SensorMount("rotated", "imu", ORIGIN, YAW, "primary")]) as (obs, data):
        data.qvel[3:6] = [1, 0, 2]
        snapshot = obs.runtime._build_and_send_sitl_sensor_snapshot(data)
        sample = obs.runtime._imu_sensor_latest_capture
        x, y, z = sample.angular_velocity_rad_s
        np.testing.assert_allclose([x, y, z], [0, -1, 2], atol=.05)
        np.testing.assert_allclose(snapshot.gyro_bmj, [-y, x, z], atol=1.e-12)


def test_auxiliary_preserves_legacy_bytes_and_physics():
    legacy = ("imu", "bar30", "dvl", "ping360")
    with observer([], sonar="ping360", dvl=True) as (obs, data):
        ticks(obs, data)
        baseline = {name: obs.packets[name] for name in legacy}
        assert not obs.named_samples and not hasattr(obs.runtime, "mounted_sensors")
    mounts = [SensorMount("extra_" + kind, kind, (.2, 0, 0), I) for kind in legacy]
    with observer(mounts, sonar="ping360", dvl=True) as (obs, data):
        before = [v.copy() for v in (data.qpos, data.qvel, data.qacc, data.ctrl)]
        ticks(obs, data)
        assert json.dumps({name: obs.packets[name] for name in legacy}) == json.dumps(baseline)
        assert obs.runtime.model.opt.timestep == .0005
        for expected, actual in zip(before, (data.qpos, data.qvel, data.qacc, data.ctrl)):
            np.testing.assert_array_equal(actual, expected)


def test_primary_dvl_and_ping_use_existing_deliveries():
    mounts = [SensorMount("base", "dvl", (0, 0, -.5), DOWN, "primary"),
              SensorMount("scan", "ping360", (.2, 0, 0), I, "primary")]
    with observer(mounts, sonar="ping360", dvl=True) as (obs, data):
        ticks(obs, data, end=60)
        for kind, key in (("dvl", "base"), ("ping360", "scan")):
            packets = obs.packets["sensor_" + key]
            assert len(packets) == len(obs.packets[kind]) > 0
            for actual, original in zip(packets, obs.packets[kind]):
                assert actual["capture_s"] == original["capture_s"]
                assert actual["arrival_s"] == original["arrival_s"]
                value = "profile" if kind == "ping360" else "velocity_frd_m_s"
                assert actual["values"][value] == original[value]
        assert obs.named_samples["base"]["values"]["altitude_m"] == pytest.approx(2.5, abs=.08)
        assert len(obs.named_samples["base"]["values"]["beam_ranges_m"]) == 4
        json.dumps(obs.named_samples, allow_nan=False)


def test_repeated_sonar_face_different_directions_and_reset_in_flight():
    mounts = [SensorMount(kind + side, kind, (.15, 0, 0), quat)
              for kind in ("ping360", "echo") for side, quat in (("bow", I), ("port", YAW))]
    with observer(mounts) as (obs, data):
        ticks(obs, data, 100, 101)
        ticks(obs, data, end=4)
        for side in ("bow", "port"):
            packet, = obs.packets["sensor_echo" + side]
            assert packet["epoch"] == 1 and packet["capture_s"] == 0
        bow, port = [obs.packets["sensor_ping360" + side][0]["values"]["profile"]
                     for side in ("bow", "port")]
        assert max(bow) > max(port) * 2
        images = [np.asarray(Image.open(BytesIO(b64decode(obs.named_samples["echo" + side]["values"]["jpeg"]))))
                  for side in ("bow", "port")]
        assert np.count_nonzero(images[0] != images[1]) > 100


def test_mission_echo_delivery_and_stale_pose():
    from uuv_mujoco.subsea.echo import Imager
    mounts = [SensorMount("bow", "echo", (.15, 0, 0), I, "primary")]
    model, data, setup = build(mounts, sonar="echo")
    obs = AssemblyObserver(model, setup, 3, mission=True)
    try:
        frame = Imager(model).capture(data)
        data.time = .04
        obs.advance(data)
        assert not obs.named_samples and obs.assembly is None
        obs.deliver_echo(frame, data.time)
        obs.deliver_echo(frame, data.time)
        assert obs.named_samples["bow"]["seq"] == 0
        assert obs.measurements["sensor_bow"]["delivered_s"] == data.time
        data.time += .01
        with pytest.raises(ValueError, match="stale"):
            obs.mounted.advance(data, True)
    finally:
        obs.runtime.shutdown()


def test_feedback_boundary_no_backfill_or_repeated_capture():
    with observer([SensorMount("fast", "imu", ORIGIN, I)]) as (obs, data):
        for i in range(42):
            data.time = i * .0025
            obs.advance(data)
        captures = [p["capture_s"] for p in obs.packets["sensor_fast"]]
        assert len(captures) >= 39
        np.testing.assert_allclose(np.diff(captures), .0025, atol=1.e-12)
        for stamp in (.50, .50, .51):
            data.time = stamp
            obs.advance(data)
        recent = [p["capture_s"] for p in obs.packets["sensor_fast"] if p["capture_s"] > .11]
        assert recent == [.50]


def test_uncompiled_layout_cannot_bind_to_old_plant():
    model, _, setup = build([])
    setup.sensor_mounts = [SensorMount("imu", "imu", (1, 0, 0), I, "primary")]
    with pytest.raises(ValueError, match="Compiled pose"):
        AssemblyObserver(model, setup, 3)


@pytest.fixture
def mission_echo():
    mounts = [SensorMount("bow", "echo", (.15, 0, 0), I, "primary")]
    model, data, setup = build(mounts, sonar="echo")
    sent = []
    obs = AssemblyObserver(model, setup, 3, mission=True,
                           send=lambda key, row: sent.append(row) if key == "sensor_bow" else None)
    try:
        yield obs, model, data, sent
    finally:
        obs.runtime.shutdown()


@pytest.mark.parametrize("previously_delivered", [True, False])
def test_mission_echo_rewind_rejects_retired_epoch_before_fresh_delivery(mission_echo, previously_delivered):
    from uuv_mujoco.subsea.echo import Imager

    obs, model, data, sent = mission_echo
    imager = Imager(model)
    old = imager.capture(data, 0, 0)
    data.time = .04
    obs.advance(data)
    if previously_delivered:
        obs.deliver_echo(old, .04)
        assert sent[0]["seq"] == 0

    data.time = 0.
    obs.advance(data)
    fresh = imager.capture(data, 0, 1)
    data.time = .04
    obs.advance(data)
    obs.deliver_echo(old, .04)
    assert not obs.named_samples and "sensor_bow" not in obs.measurements
    assert len(sent) == int(previously_delivered)
    obs.deliver_echo(fresh, .04)
    obs.deliver_echo(old, .04)
    obs.deliver_echo(fresh, .04)
    assert len(sent) == int(previously_delivered) + 1
    assert sent[-1]["seq"] == int(previously_delivered)
    assert sent[-1]["epoch"] == sent[-1]["generation"] == 1
    assert obs.named_samples["bow"] is sent[-1]


def test_mission_echo_same_time_reset_accepts_only_new_generation(mission_echo):
    from uuv_mujoco.subsea.echo import Imager

    obs, model, data, sent = mission_echo
    imager = Imager(model)
    data.time = .04
    obs.advance(data)
    old = imager.capture(data, 4, 0)
    obs.runtime.reset_odometry(scene_reset=True)
    fresh = imager.capture(data, 0, 1)
    # A post-reset capture can precede the next 100 Hz observer release.
    data.time = .08
    obs.advance(data)
    obs.deliver_echo(old, data.time)
    assert not sent and not obs.named_samples
    obs.deliver_echo(fresh, data.time)
    row, = sent
    assert (row["epoch"], row["generation"], row["seq"]) == (0, 1, 0)
    assert row["capture_s"] == .04


def test_mission_echo_rejected_frames_do_not_consume_sequence(mission_echo):
    from dataclasses import replace
    from uuv_mujoco.subsea.echo import Imager

    obs, model, data, sent = mission_echo
    imager = Imager(model)
    first = imager.capture(data, 0, 0)
    data.time = .04
    obs.advance(data)
    for bad, release in ((replace(first, epoch=1), .04), (first, .001), (first, .05),
                         (first, math.nan), (replace(first, capture_s=math.nan), .04),
                         (replace(first, arrival_s=.07), .04),
                         (replace(first, sensor_frame="sensor_other"), .04)):
        obs.deliver_echo(bad, release)
    assert not sent and not obs.named_samples
    obs.deliver_echo(first, .04)
    data.time = .1
    second = imager.capture(data, 1, 0)
    obs.advance(data)
    obs.deliver_echo(second, .12)
    assert len(sent) == 1
    data.time = .14
    obs.advance(data)
    obs.deliver_echo(replace(second, sequence=0), .14)
    obs.deliver_echo(replace(first, sequence=2), .14)
    assert len(sent) == 1
    obs.deliver_echo(second, .14)
    assert [row["seq"] for row in sent] == [0, 1]
    assert sent[-1]["capture_s"] == .1


@pytest.mark.parametrize("initial_epoch", [0, 7])
def test_mission_echo_actual_clock_releases_at_propagation_limit(mission_echo, initial_epoch):
    from uuv_mujoco.subsea.echo import EchoConfig
    from uuv_mujoco.subsea.survey import EchoClock

    obs, model, data, sent = mission_echo
    config = EchoConfig.live(range_m=30, hz=25, bins=32, beams=24, elevation_samples=1)
    clock = EchoClock(model, config, initial_epoch, min_delay_s=.02)
    if initial_epoch:
        obs.bind_echo_clock(clock)
    for step in range(9):
        data.time = step * .01
        obs.advance(data)
        for ping in clock.update(data):
            obs.deliver_echo(ping.frame, data.time)
    assert [p["capture_s"] for p in sent] == [0., .04]
    assert [p["arrival_s"] for p in sent] == [.04, .08]
    assert [p["seq"] for p in sent] == [0, 1]
    assert all(p["epoch"] == p["generation"] == 0 for p in sent)


def test_mission_echo_release_between_observer_ticks_and_expired_return(mission_echo):
    from uuv_mujoco.subsea.echo import EchoConfig, Imager
    from uuv_mujoco.subsea.survey import EchoClock

    obs, model, data, sent = mission_echo
    config = EchoConfig.live(bins=32, beams=24, elevation_samples=1)
    clock = EchoClock(model, config, epoch=3, min_delay_s=.02)
    obs.bind_echo_clock(clock)
    assert not clock.update(data)
    data.time = .0195
    obs.advance(data)
    data.time = .021
    ping, = clock.update(data)
    obs.deliver_echo(ping.frame, data.time)
    assert len(sent) == 1 and sent[0]["delivered_s"] == .021

    data.time = .20
    expired = Imager(model, config).capture(data, 1, 3)
    data.time = .40
    fresh = Imager(model, config).capture(data, 2, 3)
    data.time = .44
    obs.advance(data)
    obs.deliver_echo(expired, data.time)
    assert len(sent) == 1
    obs.deliver_echo(fresh, data.time)
    assert [row["capture_s"] for row in sent] == [0., .4]
