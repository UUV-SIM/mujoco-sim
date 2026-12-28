"""Registered Standard valve R147 transfer, including the real Newton tick path."""

import mujoco as mj
import numpy as np
import pytest
import warp as wp

from tools.standard_valve_gpu import dynamics
from tools.standard_valve_gpu.physical_assembly import _template
from tools.standard_valve_r147 import CalibratedValveEnv
from tools.standard_valve_r147.__main__ import provenance
from tools.standard_valve_r147.registration import check_model
from uuv_mujoco.assembly_runtime import open_assembly
from uuv_mujoco.physics import r147
from uuv_mujoco.station_setup import Setup

cuda = pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
pytestmark = pytest.mark.usefixtures("small_valve_batch")


def test_no_cpu_fallback_or_direct_checkpoint_identity():
    with pytest.raises(ValueError, match="CUDA"):
        CalibratedValveEnv(1, device="cpu")
    base = "0" * 64
    a = provenance(base)
    assert "uuv_mujoco/physics/newton_mujoco_step.py" in a["sources"]
    assert a["identity"] != base and a["identity"] != provenance("1" * 64)["identity"]
    assert a["identity"] == provenance(base)["identity"]
    assert a["precision"] == "fp64" and a["identity"] != provenance(base, "mixed")["identity"]
    with pytest.raises(ValueError, match="precision"):
        CalibratedValveEnv(2, precision="auto")
    with pytest.raises(ValueError):
        Setup(tool="gripper").validate_profile(r147.LIVE_PROFILE)


def test_changed_actuator_gear_is_rejected():
    model = _template("normal")[0]  # The CPU model that the CUDA plant keeps.
    with open_assembly(Setup().scene_config(), device="cpu", profile=r147.LIVE_PROFILE) as ref:
        bare = ref["physics_setup"].physics.underwater_wrench_runtime.model
        check_model(model, bare)
        model.actuator_gear[1, 0] += .001
        with pytest.raises(ValueError, match="actuator_gear"):
            check_model(model, bare)


@pytest.mark.slow
@cuda
def test_registered_post_lag_transfer_and_link_preservation():
    with pytest.raises(MemoryError):
        CalibratedValveEnv(4097)
    e = CalibratedValveEnv(2)
    try:
        e.reset([701, 702])
        p = e.plant
        with open_assembly(Setup().scene_config(), device="cpu", profile=r147.LIVE_PROFILE) as ref:
            bare = ref["physics_setup"].physics.underwater_wrench_runtime.model
            check_model(p.model, bare)
        src = p.states[0]
        rows = e._rows.numpy()
        rows["demand"][1] = [8, -12, 3, -2, -6, 9]
        e._rows.assign(rows)
        pose = src.body_q.numpy()
        twist = src.body_qd.numpy()
        pose[13, 3:] = [np.sin(.13), 0, 0, np.cos(.13)]
        pose[13, 3:] *= 1.00004
        twist[13] = [.1, .2, -.05, .6, -.22, .15]
        marker = np.arange(26*6, dtype=np.float32).reshape(-1, 6)
        src.body_q.assign(pose)
        src.body_qd.assign(twist)
        src.body_f.assign(marker)
        ctrl = p.control.mujoco.ctrl
        initial = np.zeros((2, 8), np.float32)
        initial[:, 6:] = (11., -12.)
        ctrl.assign(initial.ravel())
        e._launch(dynamics.apply, e._rows, e.active, e._forces, 13,
                  src.body_q, src.body_qd, src.body_f, ctrl)

        applied = ctrl.numpy().reshape(2, 8)
        np.testing.assert_array_equal(applied[:, 6:], initial[:, 6:])
        np.testing.assert_allclose(applied[:, :6], rows["demand"] * p.constants.lag, atol=1e-6, rtol=0)
        loads = src.body_f.numpy()
        links = np.arange(len(marker)) % 13 != 0
        np.testing.assert_array_equal(loads[links], marker[links])
        law = r147.Loads(r147.Parameters.for_profile(r147.LIVE_PROFILE))
        for i, j in enumerate(p.ids):
            quat = pose[j, [6, 3, 4, 5]].astype(float)
            matrix = np.empty(9)
            mj.mju_quat2Mat(matrix, quat/np.linalg.norm(quat))
            rot = matrix.reshape(3, 3)
            local = (twist[j].astype(float).reshape(2, 3) @ rot).ravel()
            terms = law.evaluate(rot, local, applied[i, :6].astype(float), np.zeros(3))
            np.testing.assert_allclose(e.hull.terms.numpy()[i], [terms[k] for k in r147.TERMS],
                                       atol=1e-9, rtol=0)
            params = law.params
            lift = p.constants.lift
            offset = rot @ (lift*p.constants.offset - params.lift*params.arm)
            want = terms["world"] + [0., 0., lift-params.lift, offset[1], -offset[0], 0.]
            np.testing.assert_allclose(e.world_wrench.numpy()[i], want, atol=1e-9, rtol=0)
            np.testing.assert_allclose(loads[j], want, atol=1e-5, rtol=0)
        assert not e._errors.numpy().any()
        with pytest.raises(RuntimeError, match="1024"):
            e.metrics()  # One extra replacement outside the 100-tick decision.
    finally:
        e.close()


@cuda
@pytest.mark.parametrize("precision", ["fp64", "mixed"])
def test_per_world_latches_include_padding(precision):
    e = CalibratedValveEnv(8, precision=precision)
    try:
        e.reset(range(701, 709))
        e.active.zero_()
        p = e.plant
        src = p.states[0]
        q = src.body_q.numpy()
        q[13, 2] = p.hull.surface
        q[26, 6] = 1.01
        q[39, 0] = np.nan
        src.body_q.assign(q)
        current = np.zeros((8, 3), np.float32)
        current[4, 0] = 1.e-7
        p.hull.currents.assign(current)
        control = p.control.mujoco.ctrl
        forces = np.zeros((8, 8), np.float32)
        forces[0, :2] = (35, -35)
        # The adjacent FP32 values straddle the FP64 limit of 35.00001 N.
        outside = np.float32(35.00001)
        forces[0, 0] = np.nextafter(outside, np.float32(0.))
        forces[5:, 0] = (outside, -outside, np.nan)
        control.assign(forces.ravel())
        e._launch(dynamics.apply, e._rows, e.active, e._forces, 13, src.body_q,
                  src.body_qd, src.body_f, control)
        bits = e._errors.numpy()
        assert bits[0] == 0 and bits[1] & 128 and bits[2] & 64 and bits[3] & 64
        assert bits[4] & 32 and np.all(bits[5:] & 256)
        assert (e.hull_ticks.numpy() == 1).all()
        with pytest.raises(RuntimeError, match="Invalid batch"):
            e.reset(range(701, 709))
    finally:
        e.close()


@pytest.mark.slow
@cuda
@pytest.mark.parametrize("precision", ["fp64", "mixed"])
def test_graph_matches_eager_and_reuses_buffers_after_terminal_reset(tmp_path, precision):
    for graph in (False, True):
        e = CalibratedValveEnv(2, graph=graph, precision=precision)
        try:
            e.reset([701, 702])
            with wp.ScopedStream(wp.Stream(e.device)):
                with pytest.raises(RuntimeError, match="stream"):
                    e.reference_actions()
            action = wp.array([[0., 0., 0.], [1., 0., 0.]], dtype=float, device=e.device)
            e.step(action)
            e.step(action)
            assert [m["physics_steps"] for m in e.metrics()] == [200, 200]
            if not graph:
                expected = e.obs.numpy()
                continue
            np.testing.assert_allclose(e.obs.numpy(), expected, atol=1e-6, rtol=0)
            capture = e._capture
            path = tmp_path / "pair.dot"
            wp.capture_debug_dot_print(capture, str(path), verbose=True)
            dot = path.read_text()
            assert dot.count("_replace_root_") == dot.count("_balance_") == 2
            assert dot.count("_local_twist_") == dot.count("_panels_") == 2
            assert dot.count("_reduce_") == 6
            assert "_next_position" in dot and "contacts_" in dot
            assert "HOST" not in dot and dot.count("MEMCPY") == dot.count("DtoD")
            for _ in range(e.horizon - 2):
                e.step(e.reference_actions())
            rows = e.metrics()
            assert all(m["bilateral_s"] > 0. and m["peak_force_n"] > 0. for m in rows)
            assert not e.active.numpy().any() and (e.hull_ticks.numpy() == 7500).all()
            with pytest.raises(RuntimeError, match="75 decisions"):
                e.step(action)
            e.reset([701, 702])
            assert not e.hull_ticks.numpy().any() and not e.world_wrench.numpy().any()
            # The documented rollout uses feedback from the first decision.
            # Its different approach can cause an overload during withdrawal.
            for _ in range(e.horizon):
                e.step(e.reference_actions())
            for m in rows + e.metrics():
                assert m["purchase_x_m"] is not None
                assert 0. < m["peak_force_n"] <= 500. and m["reason"] != "overload"
            e.reset([701, 702])
            e.plant.dt = .0005
            with pytest.raises(RuntimeError, match="binding"):
                e.step(action)
            e.plant.dt = .002
            state = e.plant.states[1]
            old = state.body_qd
            state.body_qd = wp.empty_like(old)
            with pytest.raises(RuntimeError, match="binding"):
                e.step(action)
            state.body_qd = old
            with pytest.raises(AttributeError):
                e.hull.precision = "mixed"
            e.step(action)
            e.step(action)
            e.metrics()
            assert e._capture is capture and (e.hull_ticks.numpy() == 200).all()
            np.testing.assert_allclose(e.obs.numpy(), expected, atol=1e-6, rtol=0)
            e.plant.hull.currents.fill_(wp.vec3(0., 0., .01))
            e.step(action)
            with pytest.raises(RuntimeError, match="Invalid batch"):
                e.metrics()
            # A rejected root gets zero lift. During the remaining ticks,
            # falling under gravity can also exceed the mixed speed limit.
            errors = e._errors.numpy()
            assert np.all(errors & 32)
            allowed = 32 if precision == "fp64" else 32 | 2048
            assert not np.any(errors & ~allowed)
        finally:
            e.close()


@cuda
@pytest.mark.parametrize("precision", ["fp64", "mixed"])
def test_panel_order_precision_and_range(precision):
    from uuv_mujoco.physics.warp_r147 import WarpR147

    e = CalibratedValveEnv(10, precision=precision)
    try:
        e.reset(range(10))
        h, p = e.hull, e.plant
        src = p.states[0]
        ctrl = p.control.mujoco.ctrl
        poses = src.body_q.numpy()
        poses[p.ids, 3:] = [0, 0, 0, 1]
        src.body_q.assign(poses)
        table = h.dynamics.coupled.facets.T.copy()
        np.testing.assert_array_equal(h.facets.numpy(), table)
        table[6] *= h.scale.value
        dtype = np.float64 if precision == "fp64" else np.float32
        np.testing.assert_array_equal(h.panels.numpy(), table.astype(dtype))
        pos, normal = table[:3, 0], table[3:6, 0]
        omega = np.array([.5, -.3, .7])
        v = src.body_qd.numpy()
        v[p.ids] = 0
        v[p.ids[1], :3] = normal
        v[p.ids[2], :3] = normal + [1e-7, -1e-7, 1e-7]
        v[p.ids[3]] = np.r_[-np.cross(omega, pos), omega]
        v[p.ids[4]] = [1.5, -1.5, 1.5, 5, -5, 5]
        v[p.ids[5], :3] = normal * 1.e-20
        src.body_qd.assign(v)
        motors = np.zeros((10, 8), np.float32)
        motors[1:, :6] = [35., -35., 1e-37, -1e-37, -6., 9.]
        # The last four stationary worlds isolate the signed site forces.
        motors[6:, :6] = np.diag([1., 1., 0., 0., -1., -1.])[[0, 1, 4, 5]]
        ctrl.assign(motors.ravel())
        WarpR147._launch_wet(h, e._inputs[src.body_q.ptr], e._shaft)
        reference = h.terms.numpy()
        e._transfer(13, src.body_q, src.body_qd, src.body_f, ctrl)
        got = h.terms.numpy()
        assert not got[0, 0].any() and not e._errors.numpy().any()
        np.testing.assert_array_equal(got[6:, r147.TERMS.index("wet")], 0.)
        np.testing.assert_array_equal(got[6:, r147.TERMS.index("active")], motors[6:, :6])
        independent = [r147.TERMS.index(k) for k in ("circulation", "damping", "active")]
        np.testing.assert_allclose(got[:, independent], reference[:, independent], atol=1e-9, rtol=0)
        force, torque = (1e-9, 1e-9) if precision == "fp64" else (5e-5, 1e-5)
        np.testing.assert_allclose(got[:, :, :3], reference[:, :, :3], atol=force, rtol=0)
        np.testing.assert_allclose(got[:, :, 3:], reference[:, :, 3:], atol=torque, rtol=0)

        e.active.zero_()
        v[p.ids[5], 0] = np.nextafter(np.float32(1.5), np.float32(2))
        v[p.ids[6], 5] = np.nextafter(np.float32(-5), np.float32(-6))
        v[p.ids[7:], 1] = (1.e30, np.inf, np.nan)
        src.body_qd.assign(v)
        e._transfer(13, src.body_q, src.body_qd, src.body_f, ctrl)
        bits = e._errors.numpy()
        assert not bits[:5].any() and np.all(bits[8:] & 64)
        if precision == "mixed":
            assert np.all(bits[5:] & 2048)
        else:
            assert not bits[5:7].any() and bits[7] & 512
        assert not src.body_f.numpy()[p.ids[bits != 0]].any()
    finally:
        e.close()
