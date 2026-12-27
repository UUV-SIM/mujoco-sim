"""Automatic live calibration must follow the active assembly across replacements."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from uuv_mujoco import simulator, station_session
from uuv_mujoco.physics.r147 import LIVE_PROFILE
from uuv_mujoco.pilot import Options, Pilot
from uuv_mujoco.station_setup import LOADOUT, Setup
from uuv_mujoco.subsea.scene import WORLDS


def test_bench_resolves_omitted_profile_without_mutating_options(monkeypatch):
    from uuv_mujoco import pilot

    @contextmanager
    def session(options, setup):
        assert setup == Setup()
        yield options

    monkeypatch.setattr(pilot, "_session", session)
    requested = Options(profile=None)
    with pilot.bench(requested) as resolved:
        assert resolved.profile == LIVE_PROFILE
        assert requested.profile is None


def select(*flags):
    args = simulator.parser().parse_args(flags)
    setup = simulator.selection(args)
    return args, setup


@pytest.mark.parametrize("flags", [(), ("--headless",), ("--sonar", "off", "--no-dvl")])
def test_only_omission_selects_live(flags):
    args, _ = select(*flags)
    assert args.requested_profile is None and args.profile == LIVE_PROFILE
    for name in ("bluerov2_cfd", "bluerov2_cad", "bluerov2_r147_pool", "bluerov2_r147", LIVE_PROFILE):
        forced, _ = select(*flags, "--profile", name)
        assert forced.requested_profile == forced.profile == name


@pytest.mark.parametrize("flags", [
    ("--vehicle", "heavy"), ("--vehicle", "scout"), ("--tool", "arm"), ("--tool", "gripper"),
    ("--current", "0", "0", ".00001"), ("--world", "wreck", "--vehicle", "heavy"), ("--simple",),
    ("--device", "cuda", "--tool", "arm"), ("--device", "cuda", "--world", "wreck", "--simple"),
    ("--controller", "direct-force"),
])
def test_incompatible_assemblies_preserve_stock_and_reject_forced_live(flags):
    assert select(*flags)[0].profile == "bluerov2_cfd"
    with pytest.raises(ValueError, match="R147|Direct-force"):
        select(*flags, "--profile", LIVE_PROFILE)


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_standard_live_follows_the_hull_on_every_map(world, device):
    flags = ["--world", world, "--device", device]
    for mode in ([], ["--headless"]):
        args, setup = select(*flags, *mode)
        assert setup.world == world and args.profile == LIVE_PROFILE
        for name in (LIVE_PROFILE, "bluerov2_cfd"):
            assert select(*flags, *mode, "--profile", name)[0].profile == name
    moving = [*flags, "--current", ".01", "0", "0"]
    assert select(*moving)[0].profile == "bluerov2_cfd"
    with pytest.raises(ValueError, match="still water"):
        select(*moving, "--profile", LIVE_PROFILE)

    original = Setup()
    fields = {k: getattr(original, k) for k in LOADOUT}
    for requested in (None, LIVE_PROFILE, "bluerov2_cfd"):
        changed, launch = original.reconfigure(dict(fields, world=world), {}, {"device": device},
                                               Options(profile=requested))
        assert changed == setup and launch.profile == requested
        assert changed.resolve_profile(requested, launch.engine, launch.device) == (requested or LIVE_PROFILE)


def test_apply_and_reset_resolve_before_scene_and_session(monkeypatch):
    from uuv_mujoco.subsea import scene

    original_build = scene.build
    seen = []

    @contextmanager
    def session(options, setup):
        seen.append(options.profile)
        yield SimpleNamespace(sub=None)

    def build(config, *, profile):
        seen.append(profile)
        return original_build(config, profile=profile)

    monkeypatch.setattr(station_session, "_session", session)
    monkeypatch.setattr(station_session.Simulation, "_wait_ready", lambda self: None)
    monkeypatch.setattr(scene, "build", build)
    args, setup = select()
    launch = Options(profile=args.requested_profile)
    fields = {k: getattr(setup, k) for k in LOADOUT}
    for generation, (world, vehicle, expected) in enumerate([
        ("pool", "standard", LIVE_PROFILE), ("wreck", "standard", LIVE_PROFILE),
        ("wreck", "heavy", "bluerov2_cfd"), ("wreck", "standard", LIVE_PROFILE),
        ("wreck", "standard", LIVE_PROFILE), ("pool", "standard", LIVE_PROFILE),
    ]):
        setup, launch = setup.reconfigure(dict(fields, vehicle=vehicle, world=world), {}, {}, launch)
        sim = station_session.Simulation(launch, lambda _: None, setup, generation)
        try:
            assert seen[-2:] == [expected, expected]
            assert sim.launch.profile is None
            launch = sim.launch
        finally:
            sim.close()


def test_reconfigure_uses_new_device_and_current_and_keeps_explicit_profile():
    setup = Setup()
    fields = {k: getattr(setup, k) for k in LOADOUT}
    for engine in ("mujoco", "newton", "legacy"):
        with pytest.raises(ValueError, match="SolverMuJoCo"):
            setup.reconfigure(fields, {}, {"engine": engine}, Options(profile=None))
    for changes in ({"current": [0., .1, 0.]},
                    {"device": "cuda", "current": [0., .1, 0.]}):
        with pytest.raises(ValueError, match="R147"):
            setup.reconfigure(fields, {}, changes, Options(profile=LIVE_PROFILE))
        changed, launch = setup.reconfigure(fields, {}, changes, Options(profile=None))
        assert changed.resolve_profile(launch.profile, launch.engine, launch.device) == "bluerov2_cfd"
        restore = {"engine": "newton-mujoco", "device": "cpu", "current": [0.] * 3}
        restored, launch = changed.reconfigure(fields, {}, restore, launch)
        assert restored.resolve_profile(launch.profile, launch.engine, launch.device) == LIVE_PROFILE
    pinned = Options(profile="bluerov2_cfd")
    assert setup.reconfigure(fields, {}, {}, pinned) == (setup, pinned)


@pytest.mark.parametrize("graph", [True, False])
@pytest.mark.parametrize("headless", [True, False])
def test_cuda_live_graph_and_direct_share_the_same_profile(graph, headless):
    flags = ["--device", "cuda", "--cuda-graph" if graph else "--no-cuda-graph"]
    if headless:
        flags.append("--headless")
    for extra in ([], ["--profile", LIVE_PROFILE]):
        args, setup = select(*flags, *extra)
        assert args.profile == LIVE_PROFILE and args.cuda_graph is graph
        pilot = Pilot(None, None, None, Options(profile=args.profile, device=args.device, cuda_graph=graph))
        pilot.latest["runtime"] = dict(device="cuda", device_actual="cuda:0", engine=args.engine,
                                       cuda_graph=graph, setup=setup.wire(), profile=LIVE_PROFILE,
                                       base_profile=LIVE_PROFILE)
        assert pilot.runtime_identity()["device_actual"] == "cuda:0"
        pilot.latest["runtime"]["device_actual"] = "cpu"
        with pytest.raises(RuntimeError, match="identity"):
            pilot.runtime_identity()


@pytest.mark.parametrize("requested", [None, LIVE_PROFILE])
def test_device_switch_preserves_live_profile_and_validates_device(requested):
    setup = Setup()
    fields = {k: getattr(setup, k) for k in LOADOUT}
    launch = Options(profile=requested)
    for device in ("cuda", "cpu"):
        setup, launch = setup.reconfigure(fields, {}, {"device": device}, launch)
        assert launch.profile == requested and launch.device == device
        assert launch.cuda_graph is (device == "cuda")
        assert setup.resolve_profile(launch.profile, launch.engine, launch.device) == LIVE_PROFILE
    with pytest.raises(ValueError, match="SolverMuJoCo"):
        setup.reconfigure(fields, {}, {"device": "unknown"}, launch)


def test_runtime_rejects_stale_or_missing_live_identity():
    pilot = Pilot(None, None, None, Options(profile=LIVE_PROFILE))
    info = dict(device="cpu", device_actual="cpu", engine="newton-mujoco", cuda_graph=False,
                setup=Setup().wire(), profile=LIVE_PROFILE, base_profile=LIVE_PROFILE)
    pilot.latest["runtime"] = info
    assert pilot.runtime_identity()["base_profile"] == LIVE_PROFILE
    for key in ("base_profile", "profile"):
        pilot.latest["runtime"] = dict(info, **{key: "bluerov2_cfd"})
        with pytest.raises(RuntimeError, match="identity"):
            pilot.runtime_identity()
        del pilot.latest["runtime"][key]
        with pytest.raises(RuntimeError, match="identity"):
            pilot.runtime_identity()


def test_runtime_accepts_the_runner_current_alias_only_on_its_matching_profile():
    pilot = Pilot(None, None, None, Options(profile="current"))
    pilot.latest["runtime"] = dict(device="cpu", device_actual="cpu", engine="newton-mujoco",
                                   cuda_graph=False, setup=Setup().wire(), base_profile="bluerov2_standard")
    assert pilot.runtime_identity()["base_profile"] == "bluerov2_standard"
    pilot.latest["runtime"]["base_profile"] = LIVE_PROFILE
    with pytest.raises(RuntimeError, match="identity"):
        pilot.runtime_identity()


def test_raw_runner_cannot_assume_a_validated_assembly(simulator):
    with pytest.raises(ValueError, match="validated station assembly"):
        simulator("--profile", LIVE_PROFILE)
