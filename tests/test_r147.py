"""Check immersed loads at the solver boundary, without any recording or private file."""
import hashlib
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from uuv_mujoco.assembly_runtime import advance_assembly, run_assembly
from uuv_mujoco.station_setup import Setup


@pytest.mark.parametrize("vehicle,tool", [("heavy", "none"), ("scout", "none"),
                                          ("standard", "gripper"), ("standard", "arm")])
def test_r147_rejects_nonmatching_assemblies(vehicle, tool):
    for suffix in ("", "_moment", "_neutral", "_pool"):
        with pytest.raises(ValueError, match="Standard"):
            Setup(vehicle, tool).validate_profile("bluerov2_r147" + suffix)


def test_trim_preserves_historical_damping_and_registered_first_moments():
    from physics.r147 import Parameters

    base, moment, neutral = (Parameters.for_profile("bluerov2_r147" + suffix)
                             for suffix in ("", "_moment", "_neutral"))
    np.testing.assert_array_equal(base.damping, [0.04424002246972033, 0.0, 1.123624238904075])
    np.testing.assert_array_equal(moment.damping, [2.9999999999892277, 2.6716295167458237, 2.2240939823433017])
    np.testing.assert_array_equal(neutral.damping, moment.damping)
    assert base.scale == moment.scale == neutral.scale == 1.
    assert base.lift == moment.lift == pytest.approx(96.94349757037067, abs=1.e-11)
    assert neutral.lift == pytest.approx(10.012 * 9.81)
    np.testing.assert_allclose(moment.arm - base.arm, [0., .0116742170787811, 0.], atol=1.e-13)
    np.testing.assert_allclose(neutral.arm * neutral.lift, base.arm * base.lift, atol=1.e-13)
    assert np.linalg.eigvalsh(base.added).min() > 0
    assert base.facets.shape == (59004, 7)
    for table in (base.added, base.facets):
        assert not table.flags.writeable


def test_pressure_nodes_and_shared_edges_use_the_exported_flu_wrenches():
    from physics.r147 import ROOT, RHO, PressureTable

    model = json.loads((ROOT / "model.json").read_bytes())
    path = ROOT / "pressure26.json"
    table = PressureTable.load(path, model["pressure26_sha256"], model["coefficients_sha256"])
    assert not table.inverse.flags.writeable and not table.values.flags.writeable
    data = json.loads(path.read_bytes())
    directions = np.array(data["directions"])
    values = np.array(data["pressure_over_q"])
    np.testing.assert_array_equal(table.wrench(np.zeros(3), RHO), 0.)

    def check(u, expected):
        actual = table.wrench(u, RHO)
        np.testing.assert_allclose(actual, .5 * RHO * (u @ u) * expected, rtol=1.e-12, atol=1.e-13)
        assert actual[:3] @ u < 0.

    for node, value in zip(directions, values, strict=True):
        check(1.7 * node, value)
    edges = set()
    for face in data["triangles"]:
        weights = np.array([.2, .3, .5])
        check(weights @ directions[face], weights @ values[face])
        # Probe each shared edge exactly once and approach it from both faces.
        for a, b, c in (np.roll(face, j) for j in range(3)):
            u = .4 * directions[a] + .6 * directions[b]
            value = .4 * values[a] + .6 * values[b]
            edge = tuple(sorted((a, b)))
            if edge not in edges:
                check(u, value)
                edges.add(edge)
            check(u + 1.e-8 * directions[c], (value + 1.e-8 * values[c]) / (1. + 1.e-8))


def test_pressure_table_rejects_changed_bytes_and_broken_hull(tmp_path):
    from physics.r147 import ROOT, PressureTable

    original = (ROOT / "pressure26.json").read_bytes()
    data = json.loads(original)
    data["triangles"][0] = data["triangles"][1]
    path = tmp_path / "pressure26.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="hash mismatch"):
        PressureTable.load(path, hashlib.sha256(original).hexdigest(), data["geometry_sha256"])
    changed = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="pressure source"):
        PressureTable.load(path, changed, "0" * 64)
    with pytest.raises(ValueError, match="pressure hull"):
        PressureTable.load(path, changed, data["geometry_sha256"])


def test_full_local_normal_pressure_and_tangential_shear_once():
    from physics.r147 import Parameters, surface_integral

    p = Parameters.for_profile("bluerov2_r147_pool")
    # Unit y arm, outward x normal, area 2. The normal speed is surge - yaw.
    # Mixed cases distinguish squaring the sum from separate translation and spin.
    cf = 0.026957039455246874
    facet = np.array([[0., 1., 0., 1., 0., 0., 2.]])
    for surge, yaw, pressure in [(3., 0., 9.), (-3., 0., 0.), (0., -1., 1.),
                                 (0., 1., 0.), (3., -1., 16.), (3., 1., 4.), (-1., -1., 0.)]:
        v = np.array([surge, 4., 0., 3., 0., yaw])
        force = -p.rho * np.array([pressure, cf * 20., cf * 15.])
        expected = np.r_[force, force[2], 0., -force[0]]
        np.testing.assert_allclose(surface_integral(facet, v, rho=p.rho), expected, rtol=0., atol=1.e-12)
    with pytest.raises(ValueError, match="unit scale"):
        surface_integral(facet, v, scale=2.)


def test_mixed_pressure_and_inertia_power_and_signs():
    from physics.r147 import TERMS, Parameters, Loads, cross_momentum

    p = Parameters.for_profile("bluerov2_r147_moment")
    solve = Loads(p)
    v = np.array([.3, -.2, .11, -.08, .15, -.31])
    static = np.array([-4., .07, 1.8, -2., .1, -1.2])
    shaft = np.array([.01, .03, -.07])
    rot = Rotation.from_rotvec([-.3, .28, -.96]).as_matrix()
    term = solve.evaluate(rot, v, static, shaft)
    assert term["pressure"] @ v < 0. and term["damping"] @ v < 0.
    assert abs(term["circulation"] @ v) < 1.e-13
    assert np.all(np.abs(term["active"]) <= np.abs(static))
    assert np.any(np.abs(term["active"]) < .99 * np.abs(static))
    assert tuple(term) == TERMS == ("pressure", "circulation", "damping", "active", "wet", "inertia", "world")
    wet = term["pressure"] + term["circulation"] + term["damping"] + p.basis.T @ (term["active"] - static)
    np.testing.assert_allclose(term["wet"], wet, rtol=0., atol=1.e-13)
    lift = rot[2] * p.lift
    rhs = term["wet"] + p.basis.T @ static + np.r_[lift - rot[2]*p.weight, np.cross(p.arm, lift) + shaft]
    acceleration = np.linalg.solve(p.dry + p.added, rhs - cross_momentum(p.dry + p.added, v))
    np.testing.assert_allclose(term["inertia"], -p.added @ acceleration - cross_momentum(p.added, v), atol=1.e-12)
    total = term["wet"] + term["inertia"]
    np.testing.assert_allclose(term["world"], np.r_[rot @ (total[:3] + lift),
                                                     rot @ (total[3:] + np.cross(p.arm, lift))])
    still = solve.evaluate(np.eye(3), np.zeros(6), static, np.zeros(3))
    np.testing.assert_array_equal(still["active"], static)
    np.testing.assert_array_equal(still["wet"], 0.)


def _trial(profile, device):
    def run(*, initial_setup, physics_setup, step_setup, **_):
        runtime = step_setup.step_runtime
        w = physics_setup.physics.underwater_wrench_runtime
        assert w.cpu_fluid.params.name == profile
        assert w.rho == pytest.approx(1000. if profile.endswith("_pool") else 1007.3812179939846)
        assert w.hydrodynamics.thruster_loop_hz == 100
        assert runtime.mujoco.resident_loads
        plant = runtime.mujoco.plant
        assert plant.device.is_cuda == (device == "cuda")
        assert plant.data.qpos.device == plant.device and not plant.solver.use_mujoco_cpu
        data = initial_setup.data
        result = []

        def targets():
            for n, u in zip(sorted(runtime.thr_target), [.12, -.25, .15, -.2, .1, -.08], strict=True):
                runtime.thr_target[n] = u

        for _ in range(81):
            advance_assembly(runtime, targets)
            result.append(np.r_[data.qpos[:7], data.qvel[:6], data.ctrl, w.last_buoy_point,
                                w.last_buoy_force, data.xfrc_applied[1]])
        if profile == "bluerov2_r147":
            from physics.r147 import TERMS, surface_integral

            # Compare before the solver rounds to FP32. CPU and CUDA can share
            # the same rounded kernel constant and still agree with each other.
            p = w.cpu_fluid.params
            velocity = plant.hull.velocity.numpy()[0]
            expected = surface_integral(p.facets, velocity, rho=p.rho)
            actual = plant.hull.terms.numpy()[0, TERMS.index("pressure")]
            assert np.linalg.norm(expected) > 1.e-6
            np.testing.assert_allclose(actual, expected, rtol=2.e-12, atol=1.e-16)
        return np.array(result)

    return run_assembly(Setup().scene_config(), run, profile=profile, device=device)


def test_r147_actual_solver_and_profile_selection():
    cpu = _trial("bluerov2_r147_moment", "cpu")
    assert cpu[-1, 9] < 0. and cpu[-1, 10] > 0.
    assert np.isfinite(cpu).all()
    assert np.max(np.abs(cpu[-1, 13:19])) > .1
    assert np.linalg.norm(cpu[-1, -6:] - cpu[0, -6:]) > 1.e-3


@pytest.mark.parametrize("suffix", ["_moment", "", "_neutral", "_pool"])
def test_r147_actual_cuda_matches_cpu(suffix):
    wp = pytest.importorskip("warp")
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    name = "bluerov2_r147" + suffix
    cpu = _trial(name, "cpu")
    gpu = _trial(name, "cuda")
    np.testing.assert_allclose(gpu[:, :13], cpu[:, :13], atol=3.e-5)
    np.testing.assert_allclose(gpu[:, 13:], cpu[:, 13:], atol=2.e-4)


def test_panel_acceleration_and_reference_are_the_same_force_law():
    from physics.r147 import Parameters, Loads, surface_integral

    p = Parameters.for_profile("bluerov2_r147")
    owner = Loads(p)
    mixed = np.random.default_rng(731).normal(size=(5, 6))
    for v in np.vstack((mixed, [0., 0., 0., .2, .4, -.7], [.2, -.3, .8, 0., 0., 0.])):
        actual = owner.integral(v)
        assert actual @ v < 0.
        np.testing.assert_allclose(actual, surface_integral(p.facets, v, p.scale),
                                   rtol=2.e-12, atol=2.e-12)


def test_standard_pool_does_not_inherit_dfki_trim_or_fitted_residuals():
    from physics.r147 import Parameters, Loads, MASS, GRAVITY

    wet = Parameters.for_profile("bluerov2_r147")
    bare = Parameters.for_profile("bluerov2_r147_pool")
    assert bare.rho == 1000. and bare.scale == 1.
    np.testing.assert_array_equal(bare.damping, np.zeros(3))
    np.testing.assert_array_equal(bare.arm, [0., 0., .02])
    assert bare.lift == MASS * GRAVITY
    assert bare.facets is wet.facets and bare.basis.shape == (6, 6)
    np.testing.assert_allclose(bare.added / bare.rho, wet.added / wet.rho, atol=1.e-12)
    assert bare.disk / bare.rho == pytest.approx(wet.disk / wet.rho)
    body = Loads(bare)
    still = body.evaluate(np.eye(3), np.zeros(6), np.zeros(6), np.zeros(3))
    np.testing.assert_allclose(still["world"], [0., 0., MASS*GRAVITY, 0., 0., 0.], atol=1.e-12)
    for sign in (-1, 1):
        for v in sign * np.eye(6):
            term = body.evaluate(np.eye(3), v, np.zeros(6), np.zeros(3))
            assert term["wet"] @ v < 0.


def test_bare_profile_runs_in_actual_standard_assembly():
    cpu = _trial("bluerov2_r147_pool", "cpu")
    assert np.max(np.abs(cpu[-1, 13:19])) > .1


@pytest.mark.parametrize("error", ["gear", "orientation", "reference", "inertia", "limit"])
def test_motor_geometry_guard_rejects_mismatched_force_frames(error):
    from physics.r147 import check_transmissions
    from uuv_mujoco.subsea.scene import build

    m = build(Setup().scene_config(), profile="bluerov2_r147_moment").model
    check_transmissions(m)
    if error == "gear":
        m.actuator_gear[0, 4] = .1
    elif error == "orientation":
        m.site_quat[m.actuator_trnid[1, 0]] = [0., 1., 0., 0.]
    elif error == "reference":
        m.actuator_trnid[0, 0] = m.actuator_trnid[1, 0]
    elif error == "inertia":
        m.body_iquat[1] = [.5, .5, .5, .5]
    else:
        m.actuator_ctrlrange[3, 1] = 10.
    with pytest.raises(ValueError, match="transmission"):
        check_transmissions(m)
