"""Loadout validation, local control isolation and station handoff."""
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock
import socket
import time

import numpy as np
import pytest

from uuv_mujoco.pilot import Pilot
from uuv_mujoco.station_setup import LOADOUT, Setup, tool_packet
from uuv_mujoco.subsea.plant import Plant
from uuv_mujoco.subsea.scene import SceneConfig


def test_scout_short_render_frame_includes_all_thrusters():
    p = Pilot.__new__(Pilot)
    p.actuator_names = ("port", "starboard", "dive")
    local, source = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with local, source:
        local.setblocking(False)
        p.sub = SimpleNamespace(_plant_socket=local)
        frame = np.arange(12, dtype="<f8")
        source.send(frame.tobytes())
        p._read_frame()
        assert p.frame is not None and np.array_equal(frame, p.frame)
        source.send(frame[:-1].tobytes())
        with pytest.raises(RuntimeError):
            p._read_frame()


@pytest.mark.parametrize("changes", [
    dict(vehicle="scout", tool="gripper"), dict(vehicle="scout", tool="arm"),
    dict(sonar=True), dict(sonar=""), dict(dvl=1), dict(dvl=None), dict(world="../farm"),
    dict(vehicle="unknown"), dict(tool="lift"), dict(extra=True),
])
def test_invalid_setup(changes):
    with pytest.raises(ValueError):
        Setup.parse({**asdict(Setup()), **changes})


def test_live_arm_parks_when_disarmed():
    p = Plant(SceneConfig(vehicle="heavy", tool="arm", sonar=False, cad=False, live_instruments=True))
    p.step(1000)
    assert np.max(np.abs(p.arm.state(p.data)["joints"])) < .04
    assert not p.data.ctrl.any()
    p.enable()
    p.arm.command([.35, 0., 0., 0.])
    p.step(500)
    angle = p.arm.state(p.data)["joints"][0]
    assert angle > .2
    p.stop()
    p.step(500)
    assert p.arm.state(p.data)["joints"][0] == pytest.approx(angle, abs=.03)
    assert not p.data.ctrl.any()


@pytest.mark.parametrize("joints", [[0., 0., 0., -180], [1, 3], [True]*4, [None]*4, [float("nan")]*4, "no"])
def test_joint_inputs_are_validated_before_dispatch(joints):
    assert tool_packet("arm", dict(pwm=1500, joints=joints), 0) is None


def test_tool_input_watchdog_and_disarm():
    from uuv_mujoco.bridge.plant_link import HEARTBEAT
    from uuv_mujoco.station_payload import ToolLink

    p = Plant(SceneConfig(tool="arm", cad=False, live_instruments=True))
    local, source = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with local, source:
        link = ToolLink(local)
        transport = SimpleNamespace()
        source.send(HEARTBEAT.pack(1., 129, 19))
        command = tool_packet("arm", dict(pwm=1100, joints=[20, 0, 0, 0]), 1.05)
        assert command is not None
        source.send(command)
        link.poll(transport, 1.1)
        link.dispatch(p, 1.1, transport._sitl_vehicle_armed)
        assert p.enabled and p.arm.pwm == 1100
        command = tool_packet("arm", dict(pwm=1900), 1.15)
        assert command is not None
        source.send(command)
        link.poll(transport, 1.2)
        link.dispatch(p, 1.2, transport._sitl_vehicle_armed)
        assert p.arm.pwm == 1900
        assert p.arm.target[0] == pytest.approx(np.deg2rad(20.))
        link.poll(transport, 1.5)
        link.dispatch(p, 1.5, transport._sitl_vehicle_armed)
        assert p.arm.pwm == 1500
        source.send(HEARTBEAT.pack(1.6, 1, 19))
        command = tool_packet("arm", dict(pwm=1100), 1.7)
        assert command is not None
        source.send(command)
        link.poll(transport, 1.8)
        link.dispatch(p, 1.8, transport._sitl_vehicle_armed)
        assert not p.enabled and p.arm.pwm == 1500
        assert np.count_nonzero(p.data.ctrl) == 0


@pytest.fixture
def station():
    from uuv_mujoco.viser_app import Console

    p = Mock(phase="Ready", busy=False, manual=False, recording=False, last_frame=time.monotonic(),
             latest={"vehicle": {"connected": True, "armed": False}})
    p.fresh.return_value = p.events.empty.return_value = True
    desk = Console(p, 8765, viewer_mode="viser")
    from uuv_mujoco.pilot import Options
    desk.simulation = Mock(generation=4, setup=Setup(), pilot=p, launch=Options())
    desk.screen = {"online": True, "enabled": True, "armed": False}
    return desk


def request(generation=4, **changes) -> dict:
    return dict(action="configure", generation=generation, stamp=time.monotonic(),
                setup={**{k: getattr(Setup(), k) for k in LOADOUT}, "world": "reef", **changes})


@pytest.mark.parametrize("block", ["generation", "armed", "owner", "pending", "busy", "offline",
                                   "queued", "mode", "unknown", "old", "same", "missions"])
def test_update_guard(station, block):
    change = request()
    if block == "generation":
        change["generation"] = 3
    elif block == "armed":
        station.pilot.latest["vehicle"]["armed"] = True
    elif block == "owner":
        station.owner = object()
    elif block == "pending":
        station.configuring = object()
    elif block == "busy":
        station.pilot.busy = True
    elif block == "offline":
        station.pilot.fresh.return_value = False
    elif block == "queued":
        station.pilot.events.empty.return_value = False
    elif block == "mode":
        station.modes.pending = "STABILIZE"
    elif block == "unknown":
        change["setup"]["dvl"] = "false"
    elif block == "old":
        change["stamp"] -= 1
    elif block == "same":
        change["setup"] = {k: getattr(Setup(), k) for k in LOADOUT}
    elif block == "missions":
        station.missions = SimpleNamespace(busy=True)
    previous = station.configuring
    station.command(object(), change)
    assert station.configuring is previous
    assert station.simulation.setup == Setup()
    station.pilot.events.put.assert_not_called()


def test_handoff_keeps_old_run_on_failure_or_ownership_change(station, monkeypatch):
    import asyncio
    from uuv_mujoco import viser_app

    before = station.simulation
    staged = Mock()
    for make in (Mock(side_effect=RuntimeError("port unavailable")), Mock(return_value=staged)):
        monkeypatch.setattr(viser_app, "Simulation", make)
        if make.side_effect is None:
            station.owner = object()
        asyncio.run(station._replace(Setup(world="farm")))
        assert station.simulation is before and station.pilot is before.pilot
        assert station.setup_error and not station.configuring
    staged.close.assert_called_once()
    before.close.assert_not_called()


def test_cancel_during_build_releases_late_session(station, monkeypatch):
    import asyncio
    import threading
    from uuv_mujoco import viser_app

    started, release = threading.Event(), threading.Event()
    new = Mock()

    def build(*args):
        started.set()
        assert release.wait(3)
        return new

    async def cancel():
        task = asyncio.create_task(station._replace(Setup(world="wind")))
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    monkeypatch.setattr(viser_app, "Simulation", build)
    asyncio.run(cancel())
    new.close.assert_called_once()
    station.simulation.close.assert_not_called()


def test_handoff_only_installs_new_pilot_and_clears_history(station, monkeypatch):
    import asyncio
    from uuv_mujoco import viser_app

    before = station.simulation
    replacement = Mock(setup=Setup(world="reef"), generation=5)
    station.samples.append({"stamp": 0})
    monkeypatch.setattr(viser_app, "Simulation", Mock(return_value=replacement))

    async def apply():
        station.command(object(), request())
        assert station.configuring is not None
        station.command(object(), {"action": "Manual", "stamp": time.monotonic()})
        assert station.owner is None
        station.command(object(), {"action": "Stop"})
        before.pilot.events.put.assert_called_once_with("Stop")
        await station.configuring

    asyncio.run(apply())
    assert station.simulation is replacement and station.pilot is replacement.pilot
    assert not station.screen and not station.samples
    before.close.assert_called_once()
    replacement.close.assert_not_called()


def test_owner_only_tool_and_no_test_commands_for_scout(station):
    p = station.pilot
    station.simulation.setup = Setup(vehicle="scout", dvl=False)
    station.command(object(), {"action": "Forward", "stamp": time.monotonic()})
    p.events.put.assert_not_called()
    station.simulation.setup = Setup(tool="gripper")
    station.owner = object()
    p.manual, p.phase = True, "Manual"
    p.latest["vehicle"]["armed"] = True
    p.latest["tool"] = dict(seq=0, enabled=True, pwm=1500)
    p.arrivals = {"tool": time.monotonic()}
    message = dict(action="tool", pwm=1900, stamp=time.monotonic())
    station.command(object(), message)
    p.sub._plant_socket.send.assert_not_called()
    station.command(station.owner, message)
    p.sub._plant_socket.send.assert_called_once()
    station.modes.pending = "ACRO"
    station.command(station.owner, message)
    p.sub._plant_socket.send.assert_called_once()


def test_cuda_assembly_passes_device_to_private_session(monkeypatch):
    from contextlib import contextmanager
    from uuv_mujoco import station_session
    from uuv_mujoco.pilot import Options
    from uuv_mujoco.subsea import scene as scene_module

    model = SimpleNamespace(nu=1, nq=7, njnt=0, actuator=lambda i: SimpleNamespace(name='thruster'))
    scene = SimpleNamespace(xml='<mujoco/>', model=model, digest='fake', hull=SimpleNamespace(motors=('thruster',)))
    pilot = SimpleNamespace(sub=object())
    seen = []
    monkeypatch.setattr(scene_module, 'build', lambda *args, **kwargs: scene)

    @contextmanager
    def session(options, setup):
        seen.append((options.device, options.engine, setup.vehicle))
        yield pilot

    monkeypatch.setattr(station_session, '_session', session)
    sim = station_session.Simulation(Options(device='cuda', engine='newton-mujoco'), lambda _: None,
                                     Setup(vehicle='heavy'))
    sim.close()
    assert seen == [('cuda', 'newton-mujoco', 'heavy')]


@pytest.mark.parametrize("engine,device,expected", [
    ("newton-mujoco", "cuda", True), ("newton-mujoco", "cpu", True),
    ("mujoco", "cpu", False), ("mujoco", "cuda", False), ("newton", "cpu", False),
    ("legacy", "cpu", False), ("legacy", "cuda", False),
])
def test_editor_and_session_share_assembly_capability(engine, device, expected):
    from uuv_mujoco.station_setup import supports_assembly
    row = {"engine": engine, "device": device}
    Setup().panel(None, row)
    assert row["assembly_supported"] is supports_assembly(engine, device) is expected


def test_device_change_keeps_the_direct_force_controller():
    from uuv_mujoco.pilot import Options

    setup = Setup(direct_force_dt=.0005)
    fields = {key: getattr(setup, key) for key in LOADOUT}
    updated, launch = setup.reconfigure(fields, {}, {"device": "cuda"}, Options(profile=None))
    assert updated == setup and updated.scene_config().dt == .0005
    assert launch.device == "cuda" and launch.engine == "newton-mujoco"
    assert updated.resolve_profile(None, launch.engine, launch.device) == "bluerov2_cfd"


def test_tool_packet_does_not_survive_disarm_and_rearm_in_one_poll():
    from uuv_mujoco.bridge.plant_link import HEARTBEAT
    from uuv_mujoco.station_payload import ToolLink

    local, source = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with local, source:
        link = ToolLink(local)
        transport = SimpleNamespace()
        source.send(HEARTBEAT.pack(1., 129, 19))
        source.send(tool_packet("gripper", {"pwm": 1100}, 1.01))
        source.send(HEARTBEAT.pack(1.02, 1, 19))
        source.send(HEARTBEAT.pack(1.03, 129, 19))
        link.poll(transport, 1.05)
        payload = Mock()
        link.dispatch(payload, 1.05, transport._sitl_vehicle_armed)
        assert not any(call.args == (None, 1100) for call in payload.arm.command.call_args_list)


def test_queued_frame_cannot_refresh_a_stalled_clock():
    p = Pilot.__new__(Pilot)
    p.actuator_names = ("port", "starboard", "dive")
    p.frame, p.last_frame = None, 0.
    local, source = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with local, source:
        local.setblocking(False)
        p.sub = SimpleNamespace(_plant_socket=local)
        frame = np.arange(12, dtype="<f8")
        frame[0] = 1.
        source.send(frame.tobytes())
        p._read_frame()
        stamp = p.last_frame
        source.send(frame.tobytes())
        frame[0] = .9
        source.send(frame.tobytes())
        p._read_frame()
        assert p.last_frame == stamp and p.frame[0] == 1.


def test_same_poll_jaw_command_preserves_just_received_arm_target():
    from uuv_mujoco.bridge.plant_link import HEARTBEAT
    from uuv_mujoco.station_payload import ToolLink

    local, source = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with local, source:
        link = ToolLink(local)
        transport = SimpleNamespace()
        source.send(HEARTBEAT.pack(2., 129, 19))
        source.send(tool_packet("arm", {"joints": [8, 0, 0, 0], "pwm": 1500}, 2.01))
        source.send(tool_packet("arm", {"pwm": 1100}, 2.011))
        link.poll(transport, 2.02)
        payload = Mock(enabled=False)
        link.dispatch(payload, 2.02, transport._sitl_vehicle_armed)
        angles, pwm = payload.arm.command.call_args.args
        assert pwm == 1100 and angles == pytest.approx([np.deg2rad(8.), 0., 0., 0.])


def test_servo_interruption_discards_tool_input_even_if_heartbeat_stays_armed():
    from uuv_mujoco.bridge.plant_link import HEARTBEAT
    from uuv_mujoco.station_payload import ToolLink

    local, source = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    p = Plant(SceneConfig(tool="arm", cad=False, live_instruments=True))
    with local, source:
        link = ToolLink(local)
        transport = SimpleNamespace()
        source.send(HEARTBEAT.pack(1., 129, 19))
        packet = tool_packet("arm", {"pwm": 1100}, 1.05)
        source.send(packet)
        link.poll(transport, 1.1)
        link.dispatch(p, 1.1, True)
        assert p.arm.pwm == 1100
        link.dispatch(p, 1.11, False)
        source.send(packet)
        link.poll(transport, 1.12)
        link.dispatch(p, 1.12, True)
        assert p.enabled and p.arm.pwm == 1500
        source.send(tool_packet("arm", {"pwm": 1900}, 1.13))
        link.poll(transport, 1.14)
        link.dispatch(p, 1.14, True)
        assert p.arm.pwm == 1900


def test_live_tool_takes_settled_feedback_and_jaw_release_before_a_new_target(station):
    desk = station
    p = desk.pilot
    desk.simulation.setup = Setup(vehicle="heavy", tool="arm")
    desk.owner = object()
    p.manual, p.phase, p.busy = True, "Manual", True
    p.latest["vehicle"]["armed"] = True
    send = p.sub._plant_socket.send

    def feedback(seq, joint=0., target=0., pwm=1500):
        p.latest["tool"] = dict(seq=seq, enabled=True, joints=[joint, 0., 0., 0.],
                                targets=[target, 0., 0., 0.], pwm=pwm)
        p.arrivals = {"tool": time.monotonic()}
        desk.tool_feedback.observe(p.latest["tool"])

    def request(pwm, joints=None):
        desk.command(desk.owner, dict(action="tool", pwm=pwm, joints=joints, stamp=time.monotonic()))

    feedback(0)
    request(1100)
    send.assert_not_called()
    for seq in range(1, 4):
        feedback(seq)
    request(1500, [10, 0, 0, 0])
    request(1100)
    request(1900, [3, 0, 0, 0])
    assert send.call_count == 1
    for seq in range(4, 8):
        feedback(seq, 0., 0.)
    request(1100)
    assert send.call_count == 1
    for seq in range(8, 12):
        feedback(seq, 9.7, 10.)
    request(1100)
    feedback(12, 9.7, 10., 1100)
    request(1900)
    request(1500, [0, 0, 0, 0])
    assert send.call_count == 2
    request(1500)
    feedback(13, 9.7, 10.)
    p.arrivals["tool"] -= 1.
    request(1900)
    assert send.call_count == 3


def test_live_tool_loss_or_stale_timestamp_cannot_renew_a_jaw(station):
    p = station.pilot
    station.simulation.setup = Setup(vehicle="heavy", tool="gripper")
    station.owner = object()
    p.manual, p.phase, p.busy = True, "Manual", True
    p.latest["vehicle"]["armed"] = True
    p.arrivals = {}
    station.command(station.owner, dict(action="tool", pwm=1900, stamp=time.monotonic()))
    p.sub._plant_socket.send.assert_not_called()
    # Release must still be allowed while jaw feedback is missing.
    station.command(station.owner, dict(action="tool", pwm=1500, stamp=time.monotonic()))
    p.sub._plant_socket.send.assert_called_once()


def test_reconfiguration_preserves_water_profile_and_mount_parameters(station, monkeypatch):
    import asyncio
    from uuv_mujoco import viser_app
    from uuv_mujoco.pilot import Options

    before = station.simulation
    before.launch = Options(profile="bluerov2_cad")
    before.setup = Setup(seed=17, current=(.1, .05, 0.), start_offset=.08, cad=False, sonar="echo",
                         echo_range_m=8., echo_hz=6., echo_tilt_deg=20)
    create = Mock(return_value=Mock(generation=5))
    monkeypatch.setattr(viser_app, "Simulation", create)

    async def apply():
        msg = request(sonar="echo", dvl=False)
        msg.update(runtime={"engine": "newton-mujoco", "device": "cuda", "fixture": "survey", "seed": 42})
        station.command(object(), msg)
        await station.configuring

    asyncio.run(apply())
    launch, _, setup, generation = create.call_args.args
    assert launch.device == "cuda" and launch.profile == "bluerov2_cad" and launch.cuda_graph
    assert setup == Setup(seed=42, current=(.1, .05, 0.), start_offset=.08, cad=False, sonar="echo",
                          echo_range_m=8., echo_hz=6., echo_tilt_deg=20, dvl=False, world="reef")
    assert generation == 5 and before.launch.device == "cpu"


@pytest.mark.parametrize("runtime", [
    {"seed": True}, {"seed": -1}, {"engine": "mujoco", "device": "cuda"},
    {"device": "auto"}, {"fixture": "lift"}, {"profile": "bluerov2_cfd"}, {"engine": "unknown"}, None,
])
def test_bad_runtime_request_cannot_launch_any_process(station, runtime):
    from uuv_mujoco.pilot import Options

    station.simulation.launch = Options()
    station.command(object(), dict(request(), runtime=runtime))
    assert station.configuring is None and station.setup_error


def test_reset_is_explicit_disarmed_and_keeps_the_identical_loadout(station, monkeypatch):
    import asyncio
    from uuv_mujoco import viser_app
    from uuv_mujoco.pilot import Options

    before = station.simulation
    before.launch = Options()
    before.setup = Setup(vehicle="heavy", tool="arm", world="wreck", seed=3)
    create = Mock(return_value=Mock(generation=5))
    monkeypatch.setattr(viser_app, "Simulation", create)
    msg = dict(action="reset", stamp=time.monotonic(), generation=4, run=before.pilot.run_id)

    async def apply():
        station.owner = object()
        station.command(station.owner, msg)
        assert not station.configuring
        station.owner = None
        station.command(object(), dict(msg, generation=3))
        station.command(object(), dict(msg, setup=request()["setup"]))
        assert not station.configuring
        station.command(object(), msg)
        assert station.configuring is not None
        await station.configuring

    asyncio.run(apply())
    create.assert_called_once_with(before.launch, viser_app._request_servo_stream, before.setup, 5)
    before.close.assert_called_once()
