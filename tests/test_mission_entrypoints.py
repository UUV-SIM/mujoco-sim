"""Entry points, lifetime, profile selection and replay use the shared plant."""
from dataclasses import replace
import json

import numpy as np
import pytest

from uuv_mujoco.station_setup import Setup
from uuv_mujoco.subsea import __main__ as cli
from uuv_mujoco.subsea.record import Recorder, Replay
from uuv_mujoco.subsea.scene import build
from uuv_mujoco.subsea.session import Session


def options(action, *arguments):
    return cli.parser().parse_args([action, *(["--out", "ignored"] if action == "run" else []), *arguments])


@pytest.mark.parametrize("action", ["run", "serve"])
def test_subsea_default_and_explicit_direct_force(action):
    args = options(action, "--world", "pool", "--vehicle", "standard", "--offset", ".16", "--no-dvl")
    config, sonar = cli.resolve(args)
    assert config.live_instruments and not config.dvl and config.dt == .0005
    assert sonar.hz == 5. and sonar.bins == 384
    assert build(config).model.body("base_link").pos == pytest.approx([-3.25, .16, -2])
    args = options(action, "--controller", "direct-force")
    direct, original_sonar = cli.resolve(args)
    assert direct.live_instruments and direct.dt == (.002 if action == "run" else .0005)
    assert original_sonar.hz == 10. and args.engine == "newton-mujoco"


@pytest.mark.parametrize("engine", ["mujoco", "legacy", "newton"])
def test_obsolete_solver_rejected_at_all_mission_boundaries(engine, tmp_path):
    from uuv_mujoco.subsea import suite
    for action in ("run", "serve"):
        with pytest.raises(SystemExit):
            options(action, "--engine", engine)
    with pytest.raises(ValueError, match="Unsupported engine"):
        Session(Setup().scene_config(), None, engine=engine)
    with pytest.raises(ValueError, match="Unsupported engine"):
        suite.matrix(tmp_path / "rejected", engine=engine)
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("arguments", [
    ["--dt", ".002"], ["--controller", "direct-force", "--profile", "bluerov2_cad"],
    ["--no-sonar", "--hz", "4"], ["--no-sonar", "--echo-tilt", "20"],
])
def test_incompatible_explicit_settings_are_rejected(arguments):
    with pytest.raises(ValueError):
        cli.resolve(options("run", *arguments))


def test_public_session_reset_and_steady_drag_use_active_profile(tmp_path):
    config = replace(Setup("standard", "none", "off", False, "pool").scene_config(),
                     start_offset=.11, hardware=False)
    session = Session(config, None, engine="newton-mujoco", device="cpu", physics_profile="bluerov2_cad")
    try:
        old = session.plant
        assert old.identity["device_actual"] == "cpu" and old.scene.profile == "bluerov2_cad"
        assert session.model is old.runtime.model and session.data is old.runtime.data
        v = np.array([.25, -.2, .3, 0., 0., 0.])
        h = old.wrench_runtime.hydrodynamics
        np.testing.assert_allclose(old.drag(v), -(h.linear_damping_diag + h.quadratic_damping_diag*abs(v))*v)
        session.manual()
        session.demand(dict(seq=0, motion=[.2, 0., 0., 0.], pwm=1500, joints=[0.] * 4))
        session.advance()
        assert old.tick == 40 and session.time == pytest.approx(.02)
        session.pause(abort=True)
        session.reset()
        assert session.plant is not old and session.time == 0.
        session.run()
        with Recorder(tmp_path / "run") as record:
            session.mission.advance(record)
            session.mission.advance(record)
            record.finish(dict(pass_check=True))
        replay = Replay(tmp_path / "run")
        assert replay.scene.digest == session.scene.digest and replay.scene.profile == old.scene.profile
        assert replay.manifest["runtime"]["scene_sha256"] == session.scene.digest
        meta = tmp_path/"run"/"manifest.json"
        row = json.loads(meta.read_text())
        row["runtime"]["base_profile"] = "bluerov2_cfd"
        meta.write_text(json.dumps(row))
        with pytest.raises(ValueError, match="digest|profile"):
            Replay(tmp_path / "run")
    finally:
        session.close()


def test_scout_cannot_silently_consume_sway_or_unsupported_jaws():
    config = replace(Setup("scout", "none", "off", False, "pool").scene_config(), hardware=False)
    session = Session(config, None, engine="newton-mujoco")
    try:
        session.manual()
        with pytest.raises(ValueError):
            session.demand(dict(seq=1, motion=[0., .1, 0., 0.], pwm=1500, joints=[0.] * 4))
        with pytest.raises(ValueError):
            session.demand(dict(seq=1, motion=[0.] * 4, pwm=1100, joints=[0.] * 4))
    finally:
        session.close()


@pytest.mark.parametrize("sonar,dvl", [("off", False), ("off", True), ("ping360", True)])
def test_shared_mission_instruments_are_causal_and_replayable(sonar, dvl, tmp_path):
    cfg = replace(Setup(sonar=sonar, dvl=dvl).scene_config(), hardware=False)
    session = Session(cfg, None, engine="newton-mujoco")
    try:
        session.run()
        path = tmp_path / "recording"
        with Recorder(path) as sink:
            for _ in range(15):
                session.mission.advance(sink)
            sink.finish({"pass": False})
        measured = session.plant.measurements
        assert ("dvl" in measured) == dvl
        assert ("ping360" in measured) == (sonar == "ping360")
        assert {"imu", "bar30"} <= measured.keys()
        for packet in measured.values():
            assert packet["seq"] >= 0
            assert 0 <= packet["capture_s"] <= packet["arrival_s"] <= packet["delivered_s"] <= session.time
        assert measured["bar30"]["pressure_pa"] > 100000.
        assert np.linalg.norm(measured["imu"]["accel_m_s2"]) > 1.
        replay = Replay(path)
        assert not replay.measurements(0.)
        saved = replay.measurements(replay.times[-1])
        assert saved["imu"]["seq"] < measured["imu"]["seq"]
        assert saved["bar30"]["delivered_s"] <= replay.times[-1]
        assert ("ping360" in saved) == (sonar == "ping360")
        if sonar == "ping360":
            ping = saved["ping360"]
            assert ping == sink.measurement_rows[-1]["ping360"]
            assert ping["profile"] and ping["delivered_s"] <= replay.times[-1]
            replay.manifest["measurements"][-1]["unknown"] = ping
            (path / "manifest.json").write_text(json.dumps(replay.manifest))
            with pytest.raises(ValueError, match="Invalid measurement packet"):
                Replay(path)
        session.pause(abort=True)
        session.reset()
        assert not session.plant.measurements
    finally:
        session.close()


def test_echo_distinguishes_propagation_and_actual_delivery():
    import struct
    from uuv_mujoco.subsea.echo import EchoConfig
    from uuv_mujoco.subsea.station import echo_packet

    cfg = replace(Setup(sonar="echo", echo_tilt_deg=20).scene_config(), hardware=False)
    session = Session(cfg, EchoConfig.live(), engine="newton-mujoco")
    try:
        wire = echo_packet(session.ping, session.epoch, session.ping_delivery_s)
        size, = struct.unpack("<I", wire[:4])
        meta = json.loads(wire[4:4+size])
        assert meta["captured"] < meta["wave_return"] < meta["arrival"]
        assert meta["arrival"] == pytest.approx(.02)
        change = dict(seed=0, tool="none", vehicle="standard", world="pool", task="survey")
        session.configure(dict(change, echo_range_m=None))
        session.configure(dict(change, echo_range_m=10., echo_hz=5.))
        assert session.config.echo_tilt_deg == 20
        with pytest.raises(ValueError):
            session.configure(dict(change, echo_tilt_deg=4))
    finally:
        session.close()


@pytest.mark.parametrize("options", [
    [], ["--vehicle", "standard", "--world", "pool"], ["--sonar", "ping360"],
    ["--preset", "subsea"], ["--device", "cuda", "--sonar", "off", "--no-dvl", "--seed", "17"],
    ["--vehicle", "heavy", "--world", "wreck", "--current", ".01", ".02", "0", "--offset", ".03"],
])
def test_real_launcher_resolves_the_same_live_and_finite_scene(options, monkeypatch, tmp_path):
    from uuv_mujoco import simulator
    from uuv_mujoco.subsea import mission_runtime

    observed = {}

    def finite(config, output, profile, **kwargs):
        observed.update(setup=Setup.from_scene(config, profile), engine=kwargs["engine"],
                        device=kwargs["device"], profile=kwargs["physics_profile"], dt=config.dt)
        return {"pass": True}

    monkeypatch.setattr(mission_runtime, "execute_common", finite)
    monkeypatch.setattr(simulator, "launch", lambda a, s, _: dict(setup=s, engine=a.engine, device=a.device,
                                                                profile=a.profile, dt=s.scene_config().dt))
    live = simulator.main(options)
    assert simulator.main(["--headless", "--out", str(tmp_path / "trial"), *options]) == 0
    assert observed == live


def test_headless_rejects_unusable_options_and_replay_mixing(tmp_path):
    from uuv_mujoco import simulator
    for args in (["--trace", "archive"], ["--port", "24208"], ["--engine", "newton", "--vehicle", "heavy"],
                 ["--save-echo"], ["--sonar", "ping360", "--range", "3"]):
        with pytest.raises(SystemExit):
            simulator.main(["--headless", "--out", str(tmp_path / "trial"), *args])


def test_finite_mission_keeps_selected_echo_range_and_rate():
    from uuv_mujoco.subsea.mission_runtime import open_mission

    cfg, echo = cli.resolve(options("run", "--vehicle", "standard", "--world", "pool",
                                    "--range", "42", "--hz", "3"))
    with open_mission(replace(cfg, hardware=False), engine="newton-mujoco", device="cpu",
                      physics_profile="bluerov2_cfd", echo=echo) as plant:
        assert plant.identity["setup"] == Setup.from_scene(cfg, echo).wire()


def test_matrix_identifies_solver_and_controller(tmp_path, monkeypatch):
    from uuv_mujoco.subsea import suite

    monkeypatch.setattr(suite, "scenarios", lambda: [])
    target = tmp_path / "direct-force"
    report = suite.matrix(target)
    protocol = json.loads((target / "protocol.json").read_text())
    assert report["engine"] == protocol["engine"] == "newton-mujoco"
    assert report["controller"] == protocol["controller"] == "direct-force"


def test_station_isolated_endpoints(monkeypatch):
    from uuv_mujoco.simulator import station_endpoints

    monkeypatch.delenv("UUV_STATION_BASE_PORT", raising=False)
    assert station_endpoints() == dict(instance=75, sdk_port=14642, sim_port=9106, zenoh_port=7550)
    monkeypatch.setenv("UUV_STATION_BASE_PORT", "26310")
    assert station_endpoints() == dict(instance=180, sdk_port=26310, sim_port=26312, zenoh_port=26316)
    monkeypatch.setenv("UUV_STATION_BASE_PORT", "65529")
    with pytest.raises(ValueError):
        station_endpoints()


@pytest.mark.parametrize("controller,dt", [("direct-force", .002), ("t200", .0005)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_controllers_use_assembly_clock_and_record(controller, dt, device, tmp_path):
    if device == "cuda" and not pytest.importorskip("warp").is_cuda_available():
        pytest.skip("Requires CUDA hardware")
    from uuv_mujoco import simulator
    from uuv_mujoco.subsea.mission_runtime import open_mission
    from uuv_mujoco.subsea.mission import Mission

    args = simulator.parser().parse_args(["--controller", controller, "--device", device, "--headless"])
    cfg = simulator.selection(args).scene_config()
    path = tmp_path / controller
    with open_mission(cfg, controller=controller, device=device, physics_profile=args.profile, echo=args.echo) as plant:
        assert plant.identity["engine"] == "newton-mujoco"
        assert plant.identity["device_actual"].split(":")[0] == device
        assert plant.identity["controller"] == controller
        assert plant.runtime.model is plant.model and plant.runtime.data is plant.data
        assert hasattr(plant.runtime, "direct_forces") == (controller == "direct-force")
        mission = Mission(plant, args.echo)
        plant.enable()
        with Recorder(path) as record:
            mission.advance(record)
            mission.advance(record)
            record.finish({"pass": False})
        assert plant.tick == plant.runtime.contact_counts["steps"]
        assert plant.data.time == pytest.approx(dt * plant.tick)
    assert Replay(path).scene.digest == plant.scene.digest


def test_trace_opens_shared_console_without_a_plant(monkeypatch):
    from unittest.mock import AsyncMock, Mock
    from uuv_mujoco import simulator, viser_app

    console = Mock(run=AsyncMock())
    replay = Mock(return_value=console)
    monkeypatch.setattr(viser_app, "replay_console", replay)
    monkeypatch.setattr(simulator, "Simulation", lambda *_: pytest.fail("Playback cannot launch SITL"))
    monkeypatch.setattr(simulator.signal, "signal", lambda *_: None)
    cli.main(["serve", "--trace", "example", "--viewer", "none", "--port", "24510"])
    assert replay.call_args.args[1:] == (24510, "none")
    console.run.assert_awaited_once_with()
