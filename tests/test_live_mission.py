"""Ownership, ordering, and a recording across manual and reference control."""
from types import SimpleNamespace

import pytest

from uuv_mujoco.assembly_runtime import open_assembly
from uuv_mujoco.bridge.assembly_observations import AssemblyObservations
from uuv_mujoco.bridge.plant_link import HEARTBEAT, MISSION_PACKET
from uuv_mujoco.station_payload import ToolLink
from uuv_mujoco.station_setup import Setup
from uuv_mujoco.subsea.live_mission import LiveMission
from uuv_mujoco.subsea.mission_runtime import CommonMissionPlant
from uuv_mujoco.subsea.record import Replay


class Inbox:
    def __init__(self):
        self.packets = []

    def setblocking(self, flag):
        assert not flag

    def recv(self, size):
        if not self.packets:
            raise BlockingIOError
        return self.packets.pop(0)


def lease(stamp, token=1, active=True, recording=False):
    return MISSION_PACKET.pack(b"MISS", stamp, token, active, recording)


def test_reference_packet_never_rearms_or_renews_a_retired_token():
    inbox = Inbox()
    link, transport = ToolLink(inbox), SimpleNamespace()
    inbox.packets = [HEARTBEAT.pack(1., 128, 19), lease(1.01)]
    link.poll(transport, 1.02)
    assert link.mission_token == 1 and not link.retired_token
    inbox.packets = [lease(1.03, active=False), lease(1.02), lease(1.04)]
    link.poll(transport, 1.05)
    assert link.retired_token == link.mission_token == 1
    inbox.packets = [lease(1.06, 2), HEARTBEAT.pack(1.07, 0, 19),
                     HEARTBEAT.pack(1.08, 128, 19), lease(1.09, 2)]
    link.poll(transport, 1.1)
    assert link.retired_token == link.mission_token == 2
    inbox.packets = [lease(1.12, 3), lease(1.39, 3), lease(2., 4)]
    link.poll(transport, 1.13)
    assert link.mission_token == 3
    inbox.packets = [lease(1.39, 3)]
    link.poll(transport, 1.4)
    assert link.retired_token == 3


def test_live_reference_on_existing_solver_with_lease_and_recording(tmp_path):
    path = tmp_path / "run"
    cfg = Setup("heavy", "arm", "echo", False, "pipeline", fixture="inspection", cad=False).scene_config()
    with open_assembly(cfg, engine="newton-mujoco") as env:
        runtime = env["step_setup"].step_runtime
        plant = CommonMissionPlant(env["args"], env["initial_setup"], runtime, env["physics_setup"].physics)
        inbox = Inbox()
        link, transport = ToolLink(inbox), SimpleNamespace()
        packets = []
        assembly = AssemblyObservations(plant.model, env["args"].setup, None,
                                        lambda name, packet: packets.append(packet))
        bridge = SimpleNamespace(_plant_link=link, _sitl_transport=transport,
                                 native_sensors=SimpleNamespace(_assembly=assembly))
        live = LiveMission(plant, bridge, path)
        try:
            inbox.packets = [HEARTBEAT.pack(1., 128, 19), lease(1.01, 0, False, True)]
            link.poll(transport, 1.02)
            assert not live.before_step(1.02)
            plant.step(43)
            live.after_step()
            origin = plant.data.time
            inbox.packets = [lease(1.03, recording=True)]
            link.poll(transport, 1.04)
            runtime.sitl_servo_runtime.last_wall["value"] = 1.04
            for step in range(41):
                assert live.before_step(1.04)
                assert link.reference
                assert plant.tick == 43 + step
                plant.step()
                live.after_step()
                if step == 0:
                    assembly.publish(plant.data, 7)
                    assembly.job.result(timeout=5)
                    assert not live.mission.survey.frames
                if step == 40:
                    assembly.publish(plant.data, 7)
                    assert live.mission.survey.frames == live.mission.echo.delivered == 1
                    assert live.mission.echo.next_sequence == 1 and not live.mission.echo.pending
            assert plant.data.time == pytest.approx(origin + .0205)
            assert live.status()["elapsed"] == pytest.approx(.0205)
            assert live.status()["stage"] == "Track"
            runtime.sitl_servo_runtime.last_wall["value"] = 0.
            assert not live.before_step(1.06)
            assert not link.reference and not plant.enabled
            assert "servo" in live.status()["reason"]
            runtime.sitl_servo_runtime.last_wall["value"] = 1.07
            inbox.packets = [lease(1.07, recording=True)]
            link.poll(transport, 1.07)
            assert not live.before_step(1.07)
            plant.step(36)
            live.after_step()
        finally:
            assembly.close()
            live.close()
        assert live.status()["saved"]
    trace = Replay(path)
    assert trace.ping(0).frame.capture_s == packets[0]["capture_s"]
    assert trace.manifest["phases"] == ["Manual", "Track"]
    assert trace.manifest["runtime"]["run"] == plant.identity["run"]
    assert trace.times[[0, -1]].tolist() == pytest.approx([origin, .06])


def test_live_transit_uses_delivered_measurements_without_a_second_imager(tmp_path):
    from uuv_mujoco.bridge.zenoh_sensors import SensorPublisher

    path = tmp_path / "survey"
    setup = Setup(cad=False)
    with open_assembly(setup.scene_config(), engine="newton-mujoco") as env:
        runtime = env["step_setup"].step_runtime
        plant = CommonMissionPlant(env["args"], env["initial_setup"], runtime, env["physics_setup"].physics)
        inbox = Inbox()
        link, transport = ToolLink(inbox), SimpleNamespace()
        sensors = SensorPublisher.__new__(SensorPublisher)
        sensors._assembly = AssemblyObservations(plant.model, setup, None, lambda *_: None)
        sensors.count = dict.fromkeys(("imu", "bar30", "dvl", "ping360"), 5)
        sensors.pub = dict.fromkeys(sensors.count, SimpleNamespace(put=lambda *args, **kwargs: None))
        sensors.clock = SimpleNamespace(sim_ns=1000000)
        bridge = SimpleNamespace(_plant_link=link, _sitl_transport=transport, native_sensors=sensors)
        live = LiveMission(plant, bridge, path)
        try:
            inbox.packets = [HEARTBEAT.pack(1., 128, 19), lease(1.01, recording=True)]
            link.poll(transport, 1.02)
            runtime.sitl_servo_runtime.last_wall["value"] = 1.02
            assert live.before_step(1.02)
            assert live.mission.echo is None and sensors._assembly.imager is None
            plant.step(2)
            for stream in sensors.count:
                if stream != "dvl":
                    sensors._send(stream, dict(capture_s=.0005, arrival_s=.001, valid=True))
            beams = [SimpleNamespace(valid=i < 2, measured_range_m=1. + i, incidence_cosine=.9,
                                     dropout_reason=None if i < 2 else "quality") for i in range(4)]
            sample = SimpleNamespace(beams=beams, velocity_valid=False, measured_velocity_frd_mps=None,
                                     altitude_estimate_m=None)
            delivery = SimpleNamespace(sample=sample, capture_time_s=.0005, arrival_time_s=.001)
            owner = SimpleNamespace(_dvl_sensor_new_deliveries=[delivery])
            state = SimpleNamespace(imu_sensor_deliveries=[], bar30_sensor_deliveries=[])
            sensors.publish(owner, state, plant.data, False)
            live.mission._scan(plant.data.time, live.record)
            assert (live.mission.dvl_total, live.mission.dvl_lost) == (1, 1)
            live.after_step()
            assert live.status()["stage"] == "Survey"
            assert not live.before_step(1.27)
            assert "lease" in live.status()["reason"]
        finally:
            live.close()
    replay = Replay(path)
    assert replay.measurements(.001).keys() == sensors.count.keys()
    assert replay.manifest["pings"] == []
    assert replay.measurements(.001)["dvl"]["beam_ranges_m"] == [1., 2., None, None]
    assert replay.arrays["dvl_ranges"][0, :2].tolist() == [1., 2.]
    assert replay.arrays["dvl_reasons"][0].tolist() == [1, 1, 2, 2]


def test_reference_tool_ownership_rejects_queued_moves_until_fresh_manual_input():
    from uuv_mujoco.station_setup import tool_packet
    from uuv_mujoco.subsea.plant import Plant
    from uuv_mujoco.subsea.scene import SceneConfig

    plant = Plant(SceneConfig(tool="arm", cad=False, live_instruments=True))
    inbox, transport = Inbox(), SimpleNamespace()
    link = ToolLink(inbox)
    inbox.packets = [HEARTBEAT.pack(1., 128, 19)]
    link.poll(transport, 1.01)
    link.dispatch(plant, 1.01, True)
    plant.arm.command([0., 0., 0., .3], 1100)
    link.reference = True
    move = dict(pwm=1900, joints=[20, 0, 0, 0])
    inbox.packets = [tool_packet("arm", move, 1.02)]
    link.poll(transport, 1.03)
    link.dispatch(plant, 1.03, True)
    assert plant.arm.pwm == 1100 and plant.arm.target.tolist() == [0., 0., 0., .3]
    link.reference = False
    plant.stop()
    inbox.packets = [tool_packet("arm", move, 1.025)]
    link.poll(transport, 1.04)
    link.dispatch(plant, 1.04, True)
    assert plant.arm.pwm == 1500 and plant.arm.target[0] == 0.
    inbox.packets = [tool_packet("arm", move, 1.05)]
    link.poll(transport, 1.06)
    link.dispatch(plant, 1.06, True)
    assert plant.arm.pwm == 1900 and plant.arm.target[0] > .3
    link.dispatch(plant, 1.07, False)
    assert not plant.enabled and plant.arm.pwm == 1500
