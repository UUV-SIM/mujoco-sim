"""Exercise the production load laws and resident kernels on CPU only."""
import json
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import pytest
import warp as wp

from physics.hull_dynamics import HullDynamics, bind_hull, steady_drag
from physics.r147 import LIVE_PROFILE, TERMS
from physics.warp_r147 import _disk
from physics.warp_vehicle_hull import WarpVehicleHull, resident_hull
from uuv_mujoco.assembly_runtime import advance_assembly, open_assembly
from uuv_mujoco.station_propulsion import mapping, profile
from uuv_mujoco.station_setup import Setup


@pytest.mark.parametrize("vehicle", ["heavy", "scout"])
def test_estimated_hulls_isolate_calibrations_and_accept_their_own_priors(vehicle):
    setup = Setup(vehicle=vehicle)
    horizontal, vertical, _, _ = mapping(setup)
    hull = SimpleNamespace(motors=horizontal + vertical, linear=tuple(range(6)), quadratic=tuple(range(6, 12)))
    base = dict(displacement_source="bluerov2_cad", cad_refined=True, linear_damping_linear=[99.] * 3)
    result = profile(setup, base, hull)
    assert "displacement_source" not in result and "cad_refined" not in result
    assert base["linear_damping_linear"] == [99.] * 3
    assert result["linear_damping_linear"] + result["linear_damping_angular"] == list(hull.linear)
    assert result["quadratic_damping_linear"] + result["quadratic_damping_angular"] == list(hull.quadratic)
    for foreign in (dict(r147=LIVE_PROFILE), dict(added_mass_linear=[1., 0., 0.]),
                    dict(added_mass_diag=[.1] * 6), dict(linear_damping_diag=[1.] * 6),
                    dict(negative_velocity_linear_damping=[1.] * 3), dict(cob_y_offset=.01),
                    dict(hydrodynamic_matrices=dict(active=True)), dict(yaw_torque_scale=.7),
                    dict(body_inertia_scale_xyz=[1., 1., 1.2]), dict(mujoco_density_scale=1.1)):
        with pytest.raises(ValueError, match="Standard-only"):
            profile(setup, foreign, hull)
    with pytest.raises(ValueError, match="motor layout"):
        profile(Setup(), {}, hull)
    hull.linear = (np.nan,) * 6
    with pytest.raises(ValueError, match="finite"):
        profile(setup, {}, hull)


@pytest.mark.parametrize("setup,requested,n", [
    (Setup(), None, 6),
    (Setup(), "bluerov2_r147", 6),
    (Setup(), "bluerov2_cad", 6),
    (Setup(vehicle="heavy", tool="gripper", current=(.16, -.08, .03)), None, 8),
    (Setup(vehicle="scout", current=(.16, -.08, .03)), "bluerov2_cad", 3),
])
def test_solver_and_resident_loads_share_one_com_wrench(setup, requested, n):
    selected = setup.resolve_profile(requested, "newton-mujoco", "cpu")
    with open_assembly(setup.scene_config(), device="cpu", profile=selected) as env:
        owner = env["step_setup"].step_runtime
        runtime = env["physics_setup"].physics.underwater_wrench_runtime
        model, data, body = runtime.model, runtime.data, runtime.base_id
        law = runtime.hydrodynamics.hull_dynamics
        with pytest.raises(ValueError, match="already bound"):
            bind_hull(runtime)
        assert model.opt.timestep == .0005 and runtime.hydrodynamics.thruster_loop_hz == 100
        assert len(owner.thr_target) == n
        if setup.vehicle != "standard":
            assert law.coupled is None and not np.any(law.added_mass_diag)
            assert runtime.hydrodynamics.displacement_hull is None
            np.testing.assert_array_equal(law.linear_damping_diag, env["args"].assembly.hull.linear)
            np.testing.assert_array_equal(law.quadratic_damping_diag, env["args"].assembly.hull.quadratic)
        if setup.tool != "none":
            extra = sum(env["args"].arm.buoyant_mass.values()) * runtime.gravity
            assert extra > 0.
            assert law.lift + extra == pytest.approx(model.body_subtreemass[body] * runtime.gravity)
        if selected.startswith("bluerov2_r147"):
            assert law.coupled.name == (requested or LIVE_PROFILE)
            with pytest.raises(ValueError, match="load law"):
                WarpVehicleHull(runtime, np.array([0]), "cpu")
        assert law.linear_damping_diag is runtime.hydrodynamics.linear_damping_diag
        assert not law.linear_damping_diag.flags.writeable
        ticks = []

        def targets():
            ticks.append(data.time)
            for i, key in enumerate(owner.thr_target):
                owner.thr_target[key] = .23 if i % 2 else -.18

        for _ in range(41):
            advance_assembly(owner, targets)
        assert owner.contact_counts["steps"] == 41
        assert data.time == pytest.approx(.0205)
        np.testing.assert_allclose(ticks, (0., .01, .02), atol=1.e-12)
        assert np.max(np.abs(data.ctrl[:n])) > .01

        _check_resident(runtime, law, selected, n)

        if law.coupled is not None:
            runtime.hydrodynamics.added_mass_diag = np.ones(6)
            with pytest.raises(ValueError, match="cannot share"):
                HullDynamics.resolve(runtime, law.coupled)
        else:
            data.qpos[:7] = [0., 0., -1., 1., 0., 0., 0.]
            data.qvel[:6] = [*setup.current, 0., 0., 0.]
            mj.mj_forward(model, data)
            runtime.apply(.0005)
            np.testing.assert_allclose(runtime.last_flow_world, 0., atol=1.e-12)
            np.testing.assert_allclose(data.xfrc_applied[body, :3], [0., 0., law.lift], atol=1.e-11)


def _check_resident(runtime, law, selected, n):
    model, data, body = runtime.model, runtime.data, runtime.base_id
    # Give the resident law the same site commands and an independent
    # nonzero reaction. Preexisting world loads must survive accumulation.
    controls = data.ctrl.copy()
    motors = SimpleNamespace(force=wp.array(controls[None, :n], dtype=float, device="cpu"))
    errors = wp.zeros(1, dtype=int, device="cpu")
    hull = resident_hull(runtime, np.array([0]), "cpu", motors, errors)
    assert hull.dynamics is law
    assert (hull.slope, hull.blend, hull.torque_scale, hull.heave_scale) == (
        law.buoyancy_slope_scale, law.buoyancy_point_blend, law.cob_torque_scale, law.heave_damping_scale)
    shaft = np.array([.05, -.03, .07])
    runtime.thruster_actuator_runtime.last_reaction_torque_body[:] = shaft
    prior = np.array([[1., 2., 3., .2, .1, -.3]], dtype=np.float32)
    for height in (-1., -.04):
        if height > -.1 and selected == "bluerov2_r147":
            continue
        data.qpos[:7] = [.1, -.2, height, np.cos(.15), np.sin(.15), 0., 0.]
        data.qvel[:6] = [.18, -.12, .03, .25, -.16, .13]
        mj.mj_forward(model, data)
        runtime.apply(.0005)
        expected = data.xfrc_applied[body].copy()
        runtime.apply(.0005)
        np.testing.assert_array_equal(data.xfrc_applied[body], expected)
        np.testing.assert_array_equal(data.ctrl, controls)
        rot = data.xmat[body].reshape(3, 3)
        v, w = runtime.body_velocity_local()
        pose = np.array([[*data.qpos[:3], *data.qpos[4:7], data.qpos[3]]])
        state = SimpleNamespace(
            body_q=wp.array(pose, dtype=wp.transform, device="cpu"),
            body_qd=wp.array(np.array([[*(rot @ v), *(rot @ w)]]), dtype=wp.spatial_vector, device="cpu"),
            body_f=wp.array(prior.copy(), dtype=wp.spatial_vector, device="cpu"),
        )
        hull.launch(state, wp.array((rot @ shaft)[None, :], dtype=wp.vec3, device="cpu"))
        assert errors.numpy()[0] == 0
        np.testing.assert_allclose(state.body_f.numpy()[0] - prior[0], expected, atol=2.e-4, rtol=1.e-5)
        if selected == "bluerov2_r147":
            state.body_qd.zero_()
            reaction = wp.zeros(1, dtype=wp.vec3, device="cpu")
            for thrust in _isolated_thrusts():
                motors.force.assign(thrust[None].astype(np.float32))
                state.body_f.zero_()
                hull.launch(state, reaction)
                assert not errors.numpy().any()
                terms = hull.terms.numpy()[0]
                np.testing.assert_array_equal(terms[TERMS.index("active")], thrust)
                np.testing.assert_array_equal(terms[TERMS.index("wet")], 0.)
            hull.fractions.fill_(.5)
            hull._launch_wet(state, reaction)
            assert errors.numpy()[0] & 16
        if height == -1. and law.coupled is None:
            np.testing.assert_allclose(runtime.last_buoy_point,
                                       data.xpos[body] + rot @ model.site("cob_site").pos, atol=1.e-12)
            relative = np.r_[v - rot.T @ runtime.hydrodynamics.water_current_world, w]
            drag = steady_drag(runtime, relative)
            assert drag @ relative < 0.
            buoy = runtime.last_buoy_force
            restoring = np.cross(runtime.last_buoy_point - data.xipos[body], buoy)
            np.testing.assert_allclose(expected, np.r_[buoy + rot @ drag[:3],
                                                       restoring + rot @ (drag[3:] + shaft)], atol=1.e-11)


def _feedback_options(tmp_path, added):
    import run_uuv_mujoco as runner

    profiles = json.loads(runner.PROFILE_PATH.read_text())
    profiles["bluerov2_cfd"].update(added_mass_linear=added[:3], added_mass_angular=added[3:])
    path = tmp_path / "feedback.json"
    path.write_text(json.dumps(profiles))
    return [
        "--headless", "--engine", "newton-mujoco", "--device", "cpu", "--thruster-loop-hz", "100",
        "--profile", "bluerov2_cfd", "--profile-file", str(path),
    ]


def _cfd_with_feedback(tmp_path, added):
    """Enter through the public profile file before any solver step."""
    import run_uuv_mujoco as runner

    args = runner.build_parser().parse_args(_feedback_options(tmp_path, added))
    args.cuda_graph = args.device_mounts = False
    selected = runner.assembly_profile(args, Setup())
    scene = tmp_path / "scene.xml"
    scene.write_text(args.assembly.xml)
    args.scene = str(scene)
    return runner.open_runtime(args, selected)


@pytest.fixture(scope="module")
def feedback_limits():
    from uuv_mujoco.subsea.scene import build

    model = build(Setup().scene_config(), profile="bluerov2_cfd").model
    root = model.body("base_link").id
    return float(model.body_mass[root]), float(min(model.body_inertia[root]))


@pytest.mark.parametrize("case", ["oversized", "linear_limit", "angular_limit"])
def test_feedback_rejected_before_cpu_solver_opens(tmp_path, feedback_limits, case):
    mass, inertia = feedback_limits
    added = [0.] * 6
    if case == "oversized":
        added[0] = 100.
    elif case == "linear_limit":
        added[1] = mass
    else:
        # All angular axes use the lightest principal inertia, including yaw.
        added[5] = inertia
    with pytest.raises(ValueError, match="stability"):
        with _cfd_with_feedback(tmp_path, added):
            pytest.fail("CPU admitted nondecaying added-mass feedback")


@pytest.mark.parametrize("scale", [0., .99])
def test_feedback_below_limit_opens_on_cpu_and_resident(tmp_path, feedback_limits, scale):
    mass, inertia = feedback_limits
    added = [0., 0., scale * mass, 0., scale * inertia, 0.]
    with _cfd_with_feedback(tmp_path, added) as env:
        runtime = env["physics_setup"].physics.underwater_wrench_runtime
        hull = WarpVehicleHull(runtime, np.array([0]), "cpu")
        assert hull.dynamics is runtime.hydrodynamics.hull_dynamics
        np.testing.assert_array_equal(hull.dynamics.added_mass_diag, added)
        assert hull.added_mass_active == (scale > 0.)


def test_standalone_feedback_rejects_unstable_profile(tmp_path, simulator):
    options = _feedback_options(tmp_path, [100., 0., 0., 0., 0., 0.])
    with pytest.raises(ValueError, match="stability"):
        simulator(*options)


def _bar30_trace(tmp_path, position=None):
    """Exercise the CPU runner at the layout-to-physics boundary with synthetic mount records."""
    import run_uuv_mujoco as runner
    from physics.warp_mounts import WarpMounts

    args = runner.build_parser().parse_args([
        "--headless", "--engine", "newton-mujoco", "--device", "cpu",
        "--profile", LIVE_PROFILE, "--thruster-loop-hz", "100",
    ])
    args.cuda_graph = args.device_mounts = False
    setup = Setup()
    selected = runner.assembly_profile(args, setup)
    root = ET.fromstring(args.assembly.xml)
    site = root.find("./worldbody/body[@name='base_link']/site[@name='bar30_site']")
    if position is not None:
        mount = SimpleNamespace(kind="bar30", role="primary", position_m=position)
        args.setup = SimpleNamespace(**{**vars(setup), "sensor_mounts": (mount,)},
                                     resolve_profile=setup.resolve_profile)
        site.set("pos", " ".join(map(str, position)))
    expected = np.fromstring(site.get("pos"), sep=" ")
    scene = tmp_path / "bar30.xml"
    scene.write_text(ET.tostring(root, encoding="unicode"))
    args.scene = str(scene)
    with runner.open_runtime(args, selected) as env:
        initial = env["initial_setup"]
        rt = env["step_setup"].step_runtime
        wrench = env["physics_setup"].physics.underwater_wrench_runtime
        assert wrench.cpu_fluid.params.name == LIVE_PROFILE
        np.testing.assert_array_equal(rt.model.site("bar30_site").pos, expected)

        def targets():
            for i, key in enumerate(sorted(rt.thr_target)):
                rt.thr_target[key] = .22 if i % 2 else -.17

        rows = []
        data = rt.data
        for _ in range(41):
            advance_assembly(rt, targets)
            rows.append(np.r_[data.qpos, data.qvel, data.ctrl, data.xfrc_applied[wrench.base_id]])
        assert np.max(np.abs(data.ctrl)) > .01
        body = wrench.base_id
        point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ expected
        depth = initial.bar30_depth_now_m()
        assert depth == pytest.approx(wrench.water_surface_z - point[2], abs=1.e-12)
        state = SimpleNamespace(**{
            k: wp.array(getattr(data, k)[None, :], dtype=float, device="cpu")
            for k in ("qpos", "qvel", "qacc")
        })
        output = wp.zeros(12, dtype=float, device="cpu")
        WarpMounts(rt.model, "cpu").launch(state, output, offset=0)
        np.testing.assert_allclose(output.numpy()[6:9], point, atol=2.e-6)
        return np.array(rows), depth


def test_live_bar30_override_changes_pressure_position_only(tmp_path):
    stock, stock_depth = _bar30_trace(tmp_path)
    moved, moved_depth = _bar30_trace(tmp_path, (.1, 0., .08))
    assert abs(moved_depth - stock_depth) > .01
    np.testing.assert_array_equal(moved, stock)


@pytest.mark.parametrize("change", ["missing", "nested", "duplicate", "moved", "fromto", "parent"])
def test_bar30_factory_guard_precedes_layout(change):
    from physics.r147 import check_factory_bar30
    from uuv_mujoco.subsea.vehicle import SCENES

    base = ET.Element("body", name="base_link")
    site = ET.parse(SCENES / "bluerov2/vehicle_body.xml").find("site[@name='bar30_site']")
    base.append(site)
    original = ET.tostring(base)
    check_factory_bar30(base)
    assert ET.tostring(base) == original
    if change == "missing":
        base.remove(site)
    elif change == "nested":
        base.remove(site)
        ET.SubElement(base, "body").append(site)
    elif change == "duplicate":
        ET.SubElement(base, "site", site.attrib)
    elif change == "moved":
        site.set("pos", ".1 0 .08")
    elif change == "fromto":
        site.set("fromto", "0 0 0 0 0 1")
    else:
        base.set("name", "other")
    with pytest.raises(ValueError, match="bar30_site"):
        check_factory_bar30(base)


def test_bar30_position_and_parent_are_bound_to_one_live_primary():
    from physics.r147 import REPLAY_PROFILES, _check_bar30
    from uuv_mujoco.subsea.scene import build

    model = build(Setup().scene_config(), profile=LIVE_PROFILE).model
    site = model.site("bar30_site")
    point = (.1, 0., .08)
    primary = SimpleNamespace(kind="bar30", role="primary", position_m=point)
    auxiliary = SimpleNamespace(kind="bar30", role="auxiliary", position_m=point)
    imu = SimpleNamespace(kind="imu", role="primary", position_m=point)
    layout = SimpleNamespace(sensor_mounts=(auxiliary, imu, primary))
    aux_only = SimpleNamespace(sensor_mounts=(auxiliary, imu))
    _check_bar30(model, LIVE_PROFILE, aux_only)
    with pytest.raises(ValueError, match="bar30_site"):
        _check_bar30(model, LIVE_PROFILE, layout)
    site.pos[:] = point
    _check_bar30(model, LIVE_PROFILE, layout)
    for setup in (None, Setup(), aux_only):
        with pytest.raises(ValueError, match="bar30_site"):
            _check_bar30(model, LIVE_PROFILE, setup)
    with pytest.raises(ValueError, match="unique"):
        _check_bar30(model, LIVE_PROFILE, SimpleNamespace(sensor_mounts=(primary, primary)))
    for name in REPLAY_PROFILES:
        with pytest.raises(ValueError, match="bar30_site"):
            _check_bar30(model, name, layout)
    site.pos[0] = np.nextafter(point[0], np.inf)
    with pytest.raises(ValueError, match="bar30_site"):
        _check_bar30(model, LIVE_PROFILE, layout)
    site.pos[:] = point
    model.site_bodyid[site.id] = 0
    with pytest.raises(ValueError, match="bar30_site"):
        _check_bar30(model, LIVE_PROFILE, layout)


def _neutral_inputs():
    from physics.r147 import Parameters

    disk = Parameters.for_profile(LIVE_PROFILE).disk
    tiny = np.array([1.e-300, 3.50167639e-308, 3.5e-308, 1.e-310, 1.e-320, np.nextafter(0., 1.), 0.])
    thrust = np.r_[tiny, -tiny]
    advance = np.copysign(.003, thrust)
    # At x = 1.75 the exact solution of q^2 (q - x) = 1 is q = 2.
    half = np.copysign(1.75 * np.sqrt(np.abs(thrust)) / np.sqrt(disk), thrust)
    return disk, np.tile(thrust, 4), np.r_[advance, -advance, np.zeros_like(thrust), half]


def _assert_neutral_limits(thrust, actual):
    assert np.isfinite(actual).all()
    assert np.all(np.abs(actual) <= np.abs(thrust))
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(thrust))
    forward, reverse, still, half = np.split(actual, 4)
    static = np.split(thrust, 4)[0]
    np.testing.assert_array_equal(forward, 0.)
    np.testing.assert_array_equal(reverse, static)
    np.testing.assert_array_equal(still, static)
    np.testing.assert_allclose(half, static / 2., rtol=1.e-15, atol=np.nextafter(0., 1.))


def test_disk_neutral_limits_and_nominal_values():
    from physics.r147 import disk_thrust

    disk, thrust, speed = _neutral_inputs()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        _assert_neutral_limits(thrust, disk_thrust(thrust, speed, disk))
    nominal = np.array([-4., .07, 1.8, -2., .1, -1.2])
    flow = np.array([-.7, .5, .18, -1., -.2, .1])
    expected = [-2.845499548189632, .014287336688632564, 1.5940930520447774, -.9734617008474976, .1, -1.2]
    np.testing.assert_array_equal(disk_thrust(nominal, flow, disk), expected)
    mixed = disk_thrust(np.r_[nominal, thrust], np.r_[flow, speed], disk)
    np.testing.assert_array_equal(mixed[:6], expected)
    _assert_neutral_limits(thrust, mixed[6:])
    assert np.isnan(disk_thrust(np.array([np.nan, 3.5e-308]), np.array([.003, np.nan]), disk)).all()


@wp.kernel
def _disk_probe(thrust: wp.array(dtype=wp.float64), speed: wp.array(dtype=wp.float64),
                disk: wp.float64, result: wp.array(dtype=wp.float64)):
    i = wp.tid()
    result[i] = _disk(thrust[i], speed[i], disk)


def test_resident_disk_neutral_limits_on_cpu():
    disk, thrust, speed = _neutral_inputs()
    args = [wp.array(a, dtype=wp.float64, device="cpu") for a in (thrust, speed)]
    result = wp.empty_like(args[0])
    wp.launch(_disk_probe, len(thrust), inputs=[*args, wp.float64(disk), result], device="cpu")
    _assert_neutral_limits(thrust, result.numpy())


def _isolated_thrusts():
    return np.diag([1., 1., 0., 0., -1., -1.])[[0, 1, 4, 5]]


def test_static_thrust_has_no_extra_wet_load():
    from physics.r147 import Loads, Parameters

    solver = Loads(Parameters.for_profile(LIVE_PROFILE))
    tiny = [1.e-310, np.nextafter(0., 1.), 0., 0., -1.e-310, -1.e-320]
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for thrust in np.vstack((_isolated_thrusts(), tiny)):
            terms = solver.evaluate(np.eye(3), np.zeros(6), thrust, np.zeros(3))
            np.testing.assert_array_equal(terms["active"], thrust)
            np.testing.assert_array_equal(terms["wet"], 0.)
            assert np.isfinite(terms["world"]).all() and terms["world"][2] > 0.


def test_live_neutral_decay_keeps_applied_wrench_finite():
    with open_assembly(Setup().scene_config(), device="cpu", profile=LIVE_PROFILE) as env:
        owner = env["step_setup"].step_runtime
        runtime = env["physics_setup"].physics.underwater_wrench_runtime
        data = runtime.data
        data.qpos[:7] = [0., 0., -1., 1., 0., 0., 0.]
        data.qvel[:6] = [.0043, 0., 0., 0., 0., 0.]
        mj.mj_forward(runtime.model, data)
        for key in owner.thr_target:
            owner.thr_target[key] = .25
        owner.update_thruster_forces(.01)
        assert np.max(np.abs(data.ctrl)) > .01
        for key in owner.thr_target:
            owner.thr_target[key] = 0.
        # Advance only the 100 Hz motor state at a fixed pose through the neutral tail.
        for _ in range(6000):
            owner.update_thruster_forces(.01)
            if np.max(np.abs(data.ctrl)) < 3.6e-308:
                break
        assert 0. < np.max(np.abs(data.ctrl)) < 3.6e-308
        for _ in range(300):
            runtime.apply(.0005)
            assert np.isfinite(data.xfrc_applied[runtime.base_id]).all()
            assert np.isfinite(runtime.cpu_fluid.last_terms["active"]).all()
            if not data.ctrl.any():
                break
            owner.update_thruster_forces(.01)
        np.testing.assert_array_equal(data.ctrl, 0.)
