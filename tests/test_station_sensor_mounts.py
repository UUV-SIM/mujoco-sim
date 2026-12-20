"""CPU-only checks for layout transport, assembly, station handoff and playback."""
import asyncio
from dataclasses import replace
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from uuv_mujoco import simulator, viser_app
from uuv_mujoco.pilot import Options, Pilot, ROOT
from uuv_mujoco.station_sensors import current_samples, streams
from uuv_mujoco.station_setup import LOADOUT, Setup
from uuv_mujoco.subsea.mission import Mission
from uuv_mujoco.subsea.plant import Plant
from uuv_mujoco.subsea.record import Recorder, Replay
from uuv_mujoco.subsea.scene import SceneConfig, build

AUX = dict(id="port", kind="bar30", position_m=[0, .2, .1], quaternion_wxyz=[1, 0, 0, 0])
PRIMARY = dict(AUX, kind="dvl", id="keel", role="primary", quaternion_wxyz=[0, 1, 0, 0])


def fields(**changes):
    return {k: getattr(Setup(), k) for k in LOADOUT} | changes


def test_factory_digest_and_old_setup_shapes():
    config = SceneConfig(world="pool", tool="none", sonar=False, cad=False)
    assert build(config).digest == "c649599e53f4cf5e0187ab7d1476539159ad44a1aaac68f3ea2ec7e3f6c5a1cc"
    assert "sensor_mounts" not in config.wire()
    for setup in (Setup(), Setup(direct_force_dt=.002)):
        assert "sensor_mounts" not in setup.wire()
        assert Setup.parse(setup.wire()) == setup
        assert replace(setup, sensor_mounts=[]) == setup
    assert Setup.parse(fields(quality=None, echo_tilt_deg=None)) == Setup()


def test_cli_station_finite_and_direct_force_share_the_same_layout(tmp_path, monkeypatch):
    path = tmp_path / "layout.json"
    path.write_text(json.dumps([AUX, PRIMARY]))
    options = ["--sensor-layout", str(path), "--simple"]
    live = simulator.selection(simulator.parser().parse_args(options))
    finite = simulator.selection(simulator.parser().parse_args(options + ["--headless"]))
    assert live == finite == Setup.parse(json.loads(json.dumps(live.wire())))
    assert Setup.from_scene(live.scene_config()) == live
    assert live.resolve_profile(None, "newton-mujoco", "cpu") == "bluerov2_cfd"
    assert replace(live, cad=True).resolve_profile(None, "newton-mujoco", "cpu") == "bluerov2_r147_live"
    execute = Mock(return_value={"pass": True})
    monkeypatch.setattr("uuv_mujoco.subsea.mission_runtime.execute_common", execute)
    assert simulator.main([*options, "--headless"]) == 0
    assert execute.call_args.args[0] == live.scene_config()
    from uuv_mujoco.subsea.__main__ import main
    assert main(["run", *options, "--controller", "direct-force"]) == 0
    assert execute.call_args.args[0].sensor_mounts == live.sensor_mounts
    assert execute.call_args.args[0].dt == .002


def test_wire_keeps_exact_pose_and_scene_identity():
    q = [.5358449343659417, .5337779430069541, .37608344041623665, .5352686799340227]
    setup = Setup(cad=False, sensor_mounts=[dict(AUX, quaternion_wxyz=q)])
    decoded = Setup.parse(json.loads(json.dumps(setup.wire())))
    assert setup == decoded
    assert build(setup.scene_config()).digest == build(decoded.scene_config()).digest


@pytest.mark.parametrize("layout", [
    None, "../layout.json", {}, [AUX, AUX], [dict(AUX, id="sensor/other")],
    [dict(AUX, position_m=[1, 2])], [dict(AUX, position_m=[0, np.nan, 1])],
    [dict(AUX, quaternion_wxyz=[0]*4)], [dict(AUX, quaternion_wxyz=[1, 0, 1, 0])],
    [PRIMARY, dict(PRIMARY, id="second")], [dict(AUX, id="x"*50000)],
])
def test_bad_draft_never_reaches_replacement(layout, monkeypatch):
    desk = viser_app.Console(Mock(), 0, viewer_mode="none")
    current = desk.simulation = Mock(generation=4, setup=Setup(), launch=Options())
    monkeypatch.setattr(desk, "_can_configure", lambda: True)
    message = dict(action="configure", generation=4, setup=fields(sensor_mounts=layout))
    assert viser_app._preview_mounts(dict(message, preview=1))["error"]
    desk._configure(message)
    assert desk.setup_error and desk.configuring is None and desk.simulation is current


@pytest.mark.parametrize("kind", ["dvl", "echo", "ping360"])
def test_disabled_primary_rejected_by_both_config_boundaries(kind):
    disabled = Setup(dvl=False, sonar="off")
    for config in (disabled, disabled.scene_config()):
        with pytest.raises(ValueError):
            replace(config, sensor_mounts=[dict(PRIMARY, kind=kind)])


def test_compiled_mounts_leave_vehicle_and_collisions_unchanged():
    base = Setup(vehicle="scout", cad=False)
    mounts = [AUX, PRIMARY, dict(AUX, id="side", kind="camera")]
    changed = replace(base, sensor_mounts=mounts)
    original, scene = (build(s.scene_config()) for s in (base, changed))
    assert original.digest != scene.digest
    assert scene.config == SceneConfig(**json.loads(json.dumps(scene.config.wire())))
    m = scene.model
    for device in (m.site("sensor_port"), m.site("dvl_site"), m.camera("sensor_side")):
        assert device.bodyid[0] == m.body("base_link").id
        np.testing.assert_allclose(device.pos, AUX["position_m"])
    np.testing.assert_allclose(m.site("dvl_site").quat, PRIMARY["quaternion_wxyz"])
    for name in ("body_mass", "body_inertia", "geom_pos", "geom_size", "geom_contype", "geom_conaffinity"):
        np.testing.assert_array_equal(getattr(m, name), getattr(original.model, name))
    assert m.opt.timestep == .0005
    moved, _ = changed.reconfigure(fields(vehicle="scout", world="wreck"), {}, {}, Options())
    assert moved.sensor_mounts == changed.sensor_mounts
    removed, _ = moved.reconfigure(fields(vehicle="scout", sensor_mounts=[]), {}, {}, Options())
    assert removed == base and build(removed.scene_config()).digest == original.digest


def test_reset_holds_layout_and_failed_build_rolls_back(monkeypatch):
    pilot = Mock(run_id="current")
    desk = viser_app.Console(pilot, 0, viewer_mode="none")
    setup = Setup(sensor_mounts=[AUX])
    old = desk.simulation = Mock(generation=4, setup=setup, launch=Options())
    monkeypatch.setattr(desk, "_can_configure", lambda: True)
    create = Mock(side_effect=TimeoutError("No sensor data"))
    monkeypatch.setattr(viser_app, "Simulation", create)

    async def reset():
        desk._configure(dict(action="reset", run=pilot.run_id, generation=4))
        await desk.configuring

    asyncio.run(reset())
    assert create.call_args.args[2:] == (setup, 5)
    assert desk.simulation is old and desk.pilot is pilot and desk.setup_error
    old.close.assert_not_called()


def packet(**changes):
    return dict(id="port", kind="bar30", role="auxiliary", run="trial", epoch=0, generation=0, seq=2,
                valid=True, values={"pressure": 121000.}, units={"pressure": "Pa"},
                frame="sensor_port", capture_s=.8, arrival_s=.9, delivered_s=.9) | changes


def test_mounted_packet_is_scoped_to_current_run_epoch_and_clock(tmp_path):
    pilot = Pilot(None, None, None, Options(record_path=tmp_path / "trial"))
    setup = Setup(sensor_mounts=[AUX])
    pilot.mount_streams = streams(setup.sensor_mounts)

    def receive(key, row):
        payload = Mock()
        payload.to_bytes.return_value = json.dumps(row).encode()
        pilot.receive(SimpleNamespace(key_expr=ROOT + key, payload=payload))

    def samples():
        return current_samples(pilot, setup.sensor_mounts)

    receive("clock", dict(epoch=0, seq=1, sim_ns=850000000))
    for bad in (packet(id="other"), packet(run="old"), packet(epoch=1), packet(arrival_s=.4),
                packet(values={"pressure": np.nan})):
        receive("sensor_port", bad)
    assert "sensor_port" not in pilot.latest
    receive("sensor_port", packet())
    assert not samples()
    receive("clock", dict(epoch=0, seq=2, sim_ns=900000000))
    receive("sensor_port", packet(seq=1))
    assert samples() == {"port": packet()}
    receive("sensor_port", packet(seq=3, capture_s=.4))
    assert samples()["port"]["seq"] == 2
    receive("sensor_port", packet(seq=3, capture_s=.91, arrival_s=.95, delivered_s=1.))
    assert samples()["port"]["seq"] == 2
    receive("clock", dict(epoch=0, seq=3, sim_ns=1000000000))
    assert samples()["port"]["seq"] == 3
    receive("clock", dict(epoch=1, seq=4, sim_ns=900000000))
    receive("sensor_port", packet(seq=8))
    assert not samples()
    receive("sensor_port", packet(epoch=1, generation=1, seq=4))
    receive("sensor_port", packet(epoch=1, generation=0, seq=5))
    assert samples()["port"]["seq"] == 4
    pilot.arrivals["sensor_port"] = time.monotonic() - 10
    assert not samples()


@pytest.mark.parametrize("custom", [False, True])
def test_trace_uses_configured_ids_and_delivery_time(tmp_path, custom):
    cfg = SceneConfig(world="pool", tool="none", sonar=False, cad=False, sensor_mounts=[AUX] if custom else [])
    plant = Plant(cfg)
    mission = Mission(plant)
    path = tmp_path / "trace"
    with Recorder(path) as recorder:
        plant.data.time = .5
        recorder.sample(mission)
        plant.data.time = 1.
        if custom:
            plant.measurements = {"sensor_port": packet(delivered_s=.95)}
        recorder.sample(mission)
        plant.data.time = 1.1
        recorder.sample(mission)
        recorder.finish({"pass": True})
    file = path / "manifest.json"
    manifest = json.loads(file.read_text())
    if not custom:
        assert "sensor_mounts" not in manifest["config"]
        del manifest["measurements"]
        file.write_text(json.dumps(manifest))
    replay = Replay(path)
    assert replay.scene.config.sensor_mounts == cfg.sensor_mounts
    assert not replay.measurements(.8)
    if custom:
        assert replay.measurements(1.)["sensor_port"] == packet(delivered_s=.95)
        assert "sensor_port" not in manifest["measurements"][2]
        assert replay.measurements(1.1) == replay.measurements(1.)
        assert not replay.measurements(.8)
        runtime = manifest["runtime"]["setup"]
        mounts = runtime.pop("sensor_mounts")
        file.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="layout"):
            Replay(path)
        runtime["sensor_mounts"] = mounts
        manifest["measurements"][1]["sensor_port"]["id"] = "unknown"
        file.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="sensor"):
            Replay(path)
    else:
        assert not replay.measurements(1.)


def test_transport_preserves_small_command_fence_and_private_validation():
    desk = viser_app.Console(None, 0, viewer_mode="none")
    desk.command = Mock()
    layout = [dict(AUX, id=f"port_{i}") for i in range(6)]
    change = dict(action="configure", setup=fields(sensor_mounts=layout))
    assert len(json.dumps(change)) > 512

    class Client:
        async def __aiter__(self):
            for row in (dict(change, action="preview_mounts", preview=7), change,
                        dict(change, action="Manual"), dict(change, action="reset")):
                yield json.dumps(row)

    client = Client()
    client.send = AsyncMock()
    asyncio.run(desk._control(client))
    reply = json.loads(client.send.call_args.args[0])
    assert reply["preview"] == 7 and len(reply["sensor_mounts"]) == 6
    desk.command.assert_called_once_with(client, change)


@pytest.mark.parametrize("data", [b'{"mounts": []}', b'[', b'\xff', b' '*65537])
def test_bad_cli_input_before_launch(tmp_path, data, monkeypatch):
    path = tmp_path / "input.json"
    path.write_bytes(data)
    launch = Mock()
    monkeypatch.setattr(simulator, "launch", launch)
    with pytest.raises(SystemExit) as error:
        simulator.main(["--sensor-layout", str(path)])
    assert error.value.code == 2
    launch.assert_not_called()


def test_finite_echo_uses_only_the_existing_delivered_frame():
    config = SceneConfig(world="pool", cad=False, tool="none",
                         sensor_mounts=[dict(PRIMARY, kind="echo")])
    from uuv_mujoco.subsea.assembly_manifest import compiled_assembly
    echo = compiled_assembly(build(config))["echo"]
    assert echo["selection"] == "sensor layout" and echo["tilt_deg"] == pytest.approx(0.)
    plant = Plant(config)
    plant.observer = Mock()
    from uuv_mujoco.subsea.echo import EchoConfig
    mission = Mission(plant, EchoConfig.live())
    plant.observer.bind_echo_clock.assert_called_once_with(mission.echo)
    ping = Mock()
    mission.echo, mission.survey = Mock(), Mock()
    mission.echo.update.return_value = [ping]
    mission._scan(.2, None)
    plant.observer.deliver_echo.assert_called_once_with(ping.frame, .2)
    mission.survey.accept.assert_called_once_with(ping)


def test_images_stay_off_command_socket_and_require_exact_current_frame():
    from base64 import b64encode

    pilot = Mock(run_id="trial")
    setup = Setup(sensor_mounts=[dict(AUX, kind="camera")])
    desk = viser_app.Console(pilot, 0, viewer_mode="none")
    source = desk.simulation = Mock(setup=setup)
    jpeg = b"\xff\xd8\xff\xd9"
    pilot.latest = {"clock": dict(epoch=0, sim_ns=1000000000),
                    "sensor_port": packet(kind="camera", values=dict(jpeg=b64encode(jpeg).decode()))}
    sample = current_samples(pilot, setup.sensor_mounts)["port"]
    assert sample["image"] and "jpeg" not in sample["values"]
    query = dict(run=["trial"], id=["port"], epoch=["0"], seq=["2"])
    ws = Mock()
    assert desk._mounted_image(ws, source, query).body == jpeg
    for wrong in (dict(run=["old"]), dict(epoch=["2"]), dict(seq=["1"]), dict(id=["../port"])):
        assert desk._mounted_image(ws, source, query | wrong) is ws.respond.return_value
        assert ws.respond.call_args.args[0] == 404


def test_stage_requires_each_configured_stream_before_handoff(monkeypatch):
    from uuv_mujoco.station_session import Simulation

    session = Simulation.__new__(Simulation)
    session.setup = Setup(sensor_mounts=[AUX, PRIMARY])
    session.scene = None
    ready = {"imu", "bar30", "clock", "vehicle", "ping360", "dvl", "sensor_keel"}
    session.pilot = Mock(phase="Ready", frame=[0], last_frame=10.,
                         latest={"vehicle": dict(connected=True, armed=False)})
    session.pilot.fresh.side_effect = ready.__contains__
    ticks = iter([10., 10., 10., 36.])
    with monkeypatch.context() as patch:
        patch.setattr("uuv_mujoco.station_session.time", SimpleNamespace(
            monotonic=lambda: next(ticks), sleep=lambda _: None))
        with pytest.raises(TimeoutError):
            session._wait_ready()
    ready.add("sensor_port")
    session.pilot.last_frame = time.monotonic()
    session._wait_ready()
