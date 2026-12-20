"""Only delivered A50 observations may enter mission counters and recordings."""
import numpy as np

from uuv_mujoco.station_setup import Setup
from uuv_mujoco.subsea.echo import EchoConfig
from uuv_mujoco.subsea.mission import Mission
from uuv_mujoco.subsea.mission_runtime import open_mission
from uuv_mujoco.subsea.plant import Plant
from uuv_mujoco.subsea.record import Recorder, Replay
from uuv_mujoco.subsea.scene import SceneConfig


def test_invalid_missing_repeated_and_future_dvl_packets():
    plant = Plant(SceneConfig(world="pool", tool="none", sonar=False, cad=False))
    try:
        mission = Mission(plant)
        plant.measurements = {"dvl": dict(seq=4, valid=False, capture_s=0.)}
        mission._scan(0., None)
        assert mission.dvl[2] == ("unavailable",) * 4
        assert (mission.dvl_total, mission.dvl_lost) == (1, 1)
        plant.measurements = {}
        mission._scan(.1, None)
        assert mission.dvl is None
        assert (mission.dvl_total, mission.dvl_lost) == (1, 1)
        plant.measurements["dvl"] = dict(seq=5, valid=True, capture_s=.1, arrival_s=.12, delivered_s=.14)
        mission._scan(.12, None)
        assert (mission.dvl_total, mission.dvl_lost) == (1, 1)
        mission._scan(.14, None)
        mission._scan(.2, None)
        assert (mission.dvl_total, mission.dvl_lost) == (2, 1)
    finally:
        plant.close()


def test_finite_trace_uses_delivered_a50_and_echo_on_their_own_clocks(tmp_path):
    cfg = Setup(sonar="echo", cad=False).scene_config()
    profile = EchoConfig.live(beams=24, bins=32, elevation_samples=1)
    out = tmp_path / "trace"
    with open_mission(cfg, engine="newton-mujoco", device="cpu", physics_profile="bluerov2_cfd", echo=profile) as p:
        mission = Mission(p, profile)
        mission.goal_steps = round(.32/cfg.dt)
        with Recorder(out, save_echo=True) as record:
            result = mission.run(record)
            record.finish(result)
    trace = Replay(out)
    packets = {}
    for i, row in enumerate(trace.manifest["measurements"]):
        ranges = trace.arrays["dvl_ranges"][i]
        if "dvl" not in row:
            assert np.isnan(ranges).all()
            continue
        dvl = row["dvl"]
        packets[dvl["seq"]] = dvl
        assert dvl["capture_s"] <= dvl["arrival_s"] <= dvl["delivered_s"] <= trace.times[i] + 1.e-9
        np.testing.assert_equal(ranges, np.asarray(dvl["beam_ranges_m"], dtype=float))
    assert result["dvl_samples"] == len(packets) > 0
    assert result["dvl_loss_samples"] == sum(not row["valid"] for row in packets.values())
    assert result["echo_delivered"] == len(trace.manifest["pings"]) == 2
    for ping in trace.manifest["pings"]:
        assert ping["capture_s"] < ping["arrival_s"] <= ping["delivered_s"]
