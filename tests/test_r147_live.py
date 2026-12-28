"""Exercise the live R147 extension independently of the recording archive."""
from types import SimpleNamespace

import numpy as np
import pytest

from physics.displacement import DisplacementHull, Solid
from physics.r147 import LIVE_PROFILE, PROFILES, Loads, Parameters, cross_momentum, surface_integral


def test_live_shares_reference_damping_and_keeps_unladen_hydrostatics():
    live = Parameters.for_profile(LIVE_PROFILE)
    pool = Parameters.for_profile("bluerov2_r147_pool")
    original = Parameters.for_profile("bluerov2_r147")
    assert live.rho == pool.rho == 1000.
    assert live.weight == live.lift == pool.lift
    np.testing.assert_array_equal(live.arm, [0., 0., .02])
    assert live.scale == original.scale == pool.scale == 1.
    np.testing.assert_array_equal(live.damping, original.damping)
    for key in ("basis", "dry", "added", "facets"):
        np.testing.assert_array_equal(getattr(live, key), getattr(pool, key))
    v = np.array([.12, -.2, .3, -.1, .4, .5])
    terms = Loads(live).evaluate(np.eye(3), v, np.arange(6.), np.zeros(3))
    np.testing.assert_allclose(terms["pressure"], surface_integral(live.facets, v, live.scale, live.rho))
    np.testing.assert_allclose(terms["damping"][3:], -original.damping * v[3:])
    np.testing.assert_array_equal(terms["damping"], [
        0., 0., 0., .1 * 0.04424002246972033, 0., -.5 * 1.123624238904075,
    ])
    drag = terms["pressure"] + terms["circulation"] + terms["damping"]
    np.testing.assert_allclose(terms["wet"], drag + live.basis.T @ (terms["active"] - np.arange(6.)))


def _runtime():
    hull = DisplacementHull([Solid("box", np.array([.03, 0., .04]), np.eye(3), np.array([.1, .1, .1]))])
    return SimpleNamespace(
        hydrodynamics=SimpleNamespace(displacement_hull=hull),
        thruster_actuator_runtime=SimpleNamespace(last_reaction_torque_body=np.array([.1, -.2, .05])),
        data=SimpleNamespace(ctrl=np.arange(6.), xfrc_applied=np.zeros((2, 6))),
        base_id=1, last_full_matrix_wrench_body=np.zeros(6),
    )


def test_partial_immersion_balances_external_motors_weight_and_inertia_once():
    p = Parameters.for_profile(LIVE_PROFILE)
    solver, rt = Loads(p), _runtime()
    origin = np.array([.7, -.4, .2])
    rot = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    com = origin + rot @ np.array([0., 0., .011])
    v = np.array([.12, -.2, .3, -.1, .4, .5])
    shaft = rt.thruster_actuator_runtime.last_reaction_torque_body
    static = rt.data.ctrl.copy()
    full = solver.evaluate(rot, v, static, shaft)
    for fraction in (1., 1. - 1.e-6, .5, 1.e-6, 0.):
        surface = origin[2] - .03 + .2 * (fraction - .5)
        solver.apply(rt, origin, rot, com, surface, v, v[:3])
        terms = solver.last_terms
        for name in ("pressure", "circulation", "damping", "active"):
            np.testing.assert_allclose(terms[name], fraction * full[name], atol=1.e-12)
        np.testing.assert_allclose(rt.last_buoy_force, [0., 0., fraction * p.lift], atol=1.e-12)
        arm = p.arm + np.array([.1 * (1. - fraction), 0., 0.])
        if fraction > 0.:
            np.testing.assert_allclose(rt.last_buoy_point, com + rot @ arm, atol=1.e-12)
        external = p.basis.T @ static + np.r_[np.zeros(3), shaft]
        lift = p.lift * rot[2]
        rhs = fraction * (full["wet"] + external + np.r_[lift, np.cross(arm, lift)])
        gravity = np.r_[-p.weight * rot[2], np.zeros(3)]
        mass = p.dry + fraction * p.added
        acc = np.linalg.solve(mass, rhs + gravity - cross_momentum(mass, v))
        world = rt.data.xfrc_applied[1]
        net = np.r_[rot.T @ world[:3], rot.T @ world[3:]] + external + gravity
        np.testing.assert_allclose(net, p.dry @ acc + cross_momentum(p.dry, v), atol=1.e-11)
        np.testing.assert_array_equal(rt.data.ctrl, static)


@pytest.mark.parametrize("profile", [name for name in PROFILES if name != LIVE_PROFILE])
def test_replay_still_requires_full_immersion(profile):
    with pytest.raises(ValueError, match="full immersion"):
        Loads(Parameters.for_profile(profile)).apply(
            _runtime(), np.zeros(3), np.eye(3), np.zeros(3), .04, np.zeros(6), np.zeros(3))


@pytest.mark.parametrize("fraction", [-.01, 1.01, np.nan, np.inf])
def test_invalid_live_geometry_is_rejected(fraction):
    rt = _runtime()
    rt.hydrodynamics.displacement_hull.submerged = lambda *args: (fraction, np.zeros(3))
    with pytest.raises(ValueError, match="submerged geometry"):
        Loads(Parameters.for_profile(LIVE_PROFILE)).apply(
            rt, np.zeros(3), np.eye(3), np.zeros(3), .04, np.zeros(6), np.zeros(3))


@pytest.mark.parametrize("stale", [True, False])
def test_live_native_fallback_warns_and_preserves_panel_law(tmp_path, monkeypatch, stale):
    import os
    from physics import r147

    monkeypatch.setattr(r147, "__file__", str(tmp_path / "r147.py"))
    source = tmp_path / "r147.cpp"
    source.touch()
    library = tmp_path / "_r147.so"
    library.touch()
    if stale:
        os.utime(library, (1, 1))
        monkeypatch.setattr(r147.ct, "CDLL", lambda path: pytest.fail("stale solver loaded"))
    else:
        monkeypatch.setattr(r147.ct, "CDLL", lambda path: SimpleNamespace(uuv_r147_facets_v2=object()))
    p = Parameters.for_profile(LIVE_PROFILE)
    with pytest.warns(RuntimeWarning, match="NumPy"):
        solver = Loads(p)
    v = np.arange(6.)
    np.testing.assert_array_equal(solver.integral(v), surface_integral(p.facets, v, p.scale, p.rho))


def _live_trace(device, graph):
    import warp as wp
    import mujoco as mj
    from uuv_mujoco.assembly_runtime import advance_assembly, open_assembly
    from uuv_mujoco.station_setup import Setup

    with open_assembly(Setup().scene_config(), device=device, profile=LIVE_PROFILE, cuda_graph=graph) as env:
        rt = env["step_setup"].step_runtime
        wrench = env["physics_setup"].physics.underwater_wrench_runtime
        data = rt.data
        assert wrench.cpu_fluid.params.name == LIVE_PROFILE
        assert rt.mujoco.resident_loads

        def targets():
            for key, value in zip(sorted(rt.thr_target), [.12, -.25, .15, -.2, .1, -.08], strict=True):
                rt.thr_target[key] = value

        for _ in range(41):
            advance_assembly(rt, targets)
        assert np.max(np.abs(data.ctrl)) > .01
        rows = []
        # Independently reseed identical poses without resetting the motor clock
        # or recapturing the graph. Include a tilted, partially immersed hull.
        for height in (-.8, -.04, .03, .8, .03, -.8):
            data.qpos[2] = wrench.water_surface_z + height
            data.qpos[3:7] = [np.cos(.1), np.sin(.1), 0., 0.]
            data.qvel[:6] = [.15, -.12, .1, .25, -.1, .08]
            mj.mj_fwdPosition(rt.model, data)
            mj.mj_fwdVelocity(rt.model, data)
            advance_assembly(rt, targets)
            rows.append(np.r_[data.qpos[:7], data.qvel[:6], data.ctrl, data.xfrc_applied[1],
                              wrench.last_buoy_point, wrench.last_buoy_force[2]])
        plant = rt.mujoco.plant
        assert plant.device.is_cuda == (device == "cuda") and not plant.solver.use_mujoco_cpu
        assert len(plant.graphs) == (2 if graph or device == "cpu" else 0)
        plant.hull.currents.fill_(wp.vec3(.1, 0., 0.))
        with pytest.raises(RuntimeError, match="still water"):
            rt.mujoco.mj_step(rt.model, data)
        result = np.array(rows)
        assert result[0, -1] > result[1, -1] > result[2, -1] > result[3, -1] == 0.
        assert result[-1, -1] == pytest.approx(result[0, -1])
        return result


@pytest.mark.parametrize("graph", [False, True])
def test_live_cuda_assembly_tracks_cpu_across_waterline(graph):
    if not pytest.importorskip("warp").is_cuda_available():
        pytest.skip("CUDA unavailable")
    cpu = _live_trace("cpu", False)
    cuda = _live_trace("cuda", graph)
    np.testing.assert_allclose(cuda[:, :13], cpu[:, :13], atol=3.e-5)
    np.testing.assert_allclose(cuda[:, 13:], cpu[:, 13:], atol=2.e-4)
