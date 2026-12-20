"""One live assembly, verified solver identity and immutable motion logs."""
from contextlib import contextmanager
from dataclasses import replace
import json
from types import SimpleNamespace
import time

import pytest

from uuv_mujoco import station_session
from uuv_mujoco.pilot import MOVES, Pilot, Options
from uuv_mujoco.station_setup import LOADOUT, Setup


@pytest.mark.parametrize("dvl", [True, False])
def test_default_and_dvl_only_session_share_scene_and_solver(monkeypatch, dvl):
    options = Options(profile="bluerov2_cfd")
    setup = Setup(dvl=dvl)
    seen = []

    @contextmanager
    def session(launch, actual):
        seen.append((launch, actual))
        yield SimpleNamespace(sub=object())

    monkeypatch.setattr(station_session, "_session", session)
    monkeypatch.setattr(station_session, "bench", lambda *_: pytest.fail("unexpected stock path"), raising=False)
    sim = station_session.Simulation(options, lambda _: None, setup)
    try:
        assert seen == [(replace(options, record_path=sim.record_path), setup)]
        assert not sim.record_path.exists()
        m = sim.scene.model
        assert m.opt.timestep == .0005
        assert m.body("base_link").pos == pytest.approx([-3.25, 0., -2.])
        assert m.geom("pool_floor").size[:2] == pytest.approx([5., 2.5])
        assert not any(m.geom(i).name.startswith("piling_target_") for i in range(m.ngeom))
        assert ("dvl_site" in [m.site(i).name for i in range(m.nsite)]) == dvl
        assert sim.pilot.scene_digest == sim.scene.digest
        assert sim.pilot.expected_setup == setup
    finally:
        sim.close()


def test_public_loadout_does_not_bypass_the_explicit_asset_contract():
    fields = Setup(tool="arm").wire()
    with pytest.raises(ValueError):
        Setup.parse(fields, {})
    assert Setup.parse({k: fields[k] for k in LOADOUT}, {}).quality == "proxy"


def test_report_never_overwrites_a_completed_test_or_mislabels_a_second_loadout(tmp_path):
    path = tmp_path/"station.json"
    path.write_text("original")
    pilot = Pilot(None, None, None, Options(report=path, device="cuda"))
    setup = Setup(world="cave", sonar="off", tool="arm")
    pilot.expected_setup = setup
    pilot.scene_digest = "a" * 64
    pilot.latest["runtime"] = dict(seq=1, device_actual="cuda:0", device="cuda", engine="newton-mujoco",
                                   setup=setup.wire(), scene_sha256=pilot.scene_digest, profile_sha256="b" * 64,
                                   profile="bluerov2_cfd", cuda_graph=True)
    pilot.arrivals["runtime"] = time.monotonic()
    pilot.full = True
    pilot.results = [dict(passed=True, name=key) for key in MOVES]
    for _ in range(2):
        pilot._complete()
    assert path.read_text() == "original"
    results = [json.loads(p.read_text()) for p in tmp_path.glob("station-*.json")]
    assert len(results) == 2
    for row in results:
        assert row["device_actual"] == "cuda:0" and row["profile_sha256"] == "b" * 64
        assert row["run"] and row["setup"] == setup.wire() and row["scene_sha256"] == pilot.scene_digest
        assert len(row["input_sha256"]) == 64 and row["armed"] is False
    pilot.latest["runtime"]["device_actual"] = "cpu"
    with pytest.raises(RuntimeError, match="identity"):
        pilot._complete()


def test_mismatched_channels_are_never_reported_as_scout_motors():
    row = {"pwm": [1500] * 6}
    Setup(vehicle="scout").panel(None, row)
    assert row["pwm"] is None


@pytest.mark.parametrize("backend", ["cpu", "cuda", "mujoco"])
def test_contact_ledger_uses_solver_outputs_before_display_refresh(backend):
    from sim.runtime.physics_step_guard import record_contacts

    counts = {}
    data = SimpleNamespace(ncon=99)
    driver = SimpleNamespace()
    for n in [0, 2, 0, 4]:
        if backend == "cuda":
            driver.resident_cuda = True
            driver.plant = SimpleNamespace(frame=SimpleNamespace(status=[0, 0, 0, n]))
        elif backend == "cpu":
            driver.contact_data = SimpleNamespace(ncon=n)
        else:
            data.ncon = n
        record_contacts(driver, data, counts)
    assert counts == {"steps": 4, "contact_steps": 2, "max_contacts": 4}


def test_private_trace_keeps_plant_and_sensor_data_separate():
    import io
    import numpy as np

    from uuv_mujoco.viser_app import write_station_sample

    stream = io.StringIO()
    pilot = Pilot(None, None, None, Options())
    pilot.frame = np.r_[.5, 3., [-3., 2., -1., 1., 0., 0., 0.], np.zeros(6)]
    pilot.last_frame = time.monotonic()
    row = dict(online=True, sensor_seq=[1, 4, 5, 7], pressure=120000., pwm=[1500]*6,
               visual_v1={"run": pilot.run_id, "frames": [{"src": "/camera.jpg"}]})
    write_station_sample(stream, pilot, row)
    saved = json.loads(stream.getvalue())
    assert saved["truth"]["position_m"] == [-3., 2., -1.]
    assert saved["truth"]["display_contacts"] == 3
    assert saved["pressure"] == 120000. and saved["pwm"] == [1500] * 6
    assert saved["visual_v1"] == {"run": pilot.run_id} and row["visual_v1"]["frames"]
    pilot.last_frame -= 1.
    stream = io.StringIO()
    write_station_sample(stream, pilot, row)
    assert json.loads(stream.getvalue())["truth"] is None


@pytest.mark.parametrize("foreign", ["wrong-run", None, ""])
def test_managed_runtime_rejects_foreign_or_missing_run_before_sequence_tracking(tmp_path, foreign):
    from uuv_mujoco.pilot import ROOT

    pilot = Pilot(None, None, None, Options(record_path=tmp_path / "correct-run"))
    assert pilot.run_id == "correct-run"
    pilot.expected_setup = Setup("heavy", "arm", "echo", True, "pipeline", fixture="inspection")
    pilot.scene_digest = "a" * 64
    valid = dict(run=pilot.run_id, seq=5, device_actual="cpu", device="cpu", engine="newton-mujoco",
                 setup=pilot.expected_setup.wire(), scene_sha256=pilot.scene_digest, cuda_graph=False)
    invalid = dict(valid, run=foreign, seq=2**62)
    if foreign is None:
        del invalid["run"]

    def receive(packet):
        payload = SimpleNamespace(to_bytes=lambda: json.dumps(packet).encode())
        pilot.receive(SimpleNamespace(key_expr=ROOT + "runtime", payload=payload))

    receive(invalid)
    assert "runtime" not in pilot.latest and "runtime" not in pilot.arrivals
    receive(valid)
    arrival = pilot.arrivals["runtime"]
    receive(invalid)
    assert pilot.latest["runtime"] == valid and pilot.arrivals["runtime"] == arrival
    assert "runtime" not in pilot.lost
    receive(dict(valid, seq=6))
    assert pilot.latest["runtime"]["seq"] == 6 and pilot.lost["runtime"] == 0
    assert pilot.runtime_identity()["run"] == pilot.run_id
    pilot.latest["runtime"] = invalid
    with pytest.raises(RuntimeError, match="identity"):
        pilot.runtime_identity()
