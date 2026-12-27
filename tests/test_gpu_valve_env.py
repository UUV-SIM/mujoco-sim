"""Only the opt-in resident Standard action path, no learner or station."""

import json

import numpy as np
import pytest
import warp as wp

from tools.standard_valve_gpu import task
from tools.standard_valve_gpu.dynamics import Record
from tools.standard_valve_gpu.env import GPUValveEnv
from tools.standard_valve_gpu.physical_assembly import spawn
from uuv_mujoco.subsea.standard_valve import VALVE, ValveEnv

pytestmark = [
    pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable"),
    pytest.mark.usefixtures("small_valve_batch"),
]


def test_interface_rejections_and_latched_bad_action():
    with pytest.raises(ValueError):
        GPUValveEnv(1, device="cpu")
    with pytest.raises(MemoryError):
        GPUValveEnv(4097)
    e = GPUValveEnv(2)
    try:
        with pytest.raises(RuntimeError):
            e.metrics()
        for bad in ([1], [1, -2], [1, 2.0]):
            with pytest.raises(ValueError):
                e.reset(bad)
        e.reset([701, 702])
        with pytest.raises(RuntimeError, match="active"):
            e.reset([701, 702])
        with pytest.raises(ValueError):
            e.step(wp.zeros((3, 2), device=e.device))
        with pytest.raises(ValueError):
            e.step(wp.zeros((2, 3), device="cpu"))
        e.step(wp.array([[1.01, 0., 0.], [0., np.nan, 0.]], dtype=float, device=e.device))
        with pytest.raises(RuntimeError, match="bits 1"):
            e.metrics()
        assert e._errors.numpy().tolist() == [1, 1]
        with pytest.raises(RuntimeError, match="bits 1"):
            e.reset([701, 702])
    finally:
        e.close()


def _assert_reset(e, seeds):
    p = e.plant
    obs = e.reset(seeds).numpy()
    assert p.data.nworld == len(seeds) == p.rigid.world_count
    assert not p.solver.use_mujoco_cpu and p.solver.mjw_model.opt.run_collision_detection
    assert p.arm.kind == "gripper" and p.arm.arm_j.shape == (0,)
    assert obs.shape == (len(seeds), 31) and np.isfinite(obs).all()
    assert e.observation_names == ValveEnv.observation_names
    assert not p.data.nacon.numpy().any() and p.data.eq_active.numpy().all()
    for array in (p.data.qvel, p.data.qacc_warmstart, p.data.ctrl, p.data.time, p.data.overflow,
                  p.control.mujoco.ctrl, p.arm.initialized, p.arm.jaw_targets, p.arm.jaw_direction,
                  e.reward, e.terminated, e.truncated):
        assert not array.numpy().any()
    assert e.active.numpy().all() and p.arm.reset_pending.numpy().all()
    q = p.data.qpos.numpy()
    for state in p.states:
        assert np.array_equal(state.joint_q.numpy().reshape(-1, 17)[:, :3], q[:, :3])
        assert not state.joint_qd.numpy().any()
    for i, row in enumerate(e.snapshot()):
        assert row["seed"] == seeds[i] and row["tick"] == 0 and not row["bilateral"]
        assert row["position_m"] == pytest.approx(spawn(seeds[i])[1], rel=0, abs=5.e-8)
        assert row["jaw_left_rad"] == row["jaw_right_rad"] > .59 and row["valve_rad"] == 0.
        assert q[i, 13] == pytest.approx(.0135)
    return obs


@pytest.mark.slow
def test_peer_commands_reset_graph_and_frozen_terminal():
    e = GPUValveEnv(3, trace=True)
    try:
        arrays = e.obs, e.reward, e.active, e.terminated, e.truncated
        pointers = [a.ptr for a in arrays]
        results = []
        for repeat in range(2):
            obs = _assert_reset(e, [701, 702, 701])
            if repeat:
                assert np.array_equal(obs, initial)
            initial = obs.copy()
            terminal = None
            for i in range(e.horizon):
                a = e.reference_actions()
                commands = a.numpy()
                commands[1] = 0.
                commands[2] = [-1., -1., 1.] if repeat else [1., 1., -1.]
                a.assign(commands)
                # Execute free motion and a contact block without graph replay.
                e.graph = not (repeat and i in (0, 22))
                e.step(a)
                rows = e.metrics()
                if i == 0:
                    if repeat:
                        delta = np.subtract(rows[0]["position_m"], rows[2]["position_m"])
                        assert np.linalg.norm(delta) > .005
                    first = e.trace.numpy()[0]
                    if repeat:
                        np.testing.assert_allclose(first["q"], free["q"], rtol=0, atol=1.e-6)
                        np.testing.assert_allclose(first["applied"], free["applied"], rtol=0, atol=1.e-4)
                    free = first.copy()
                if i == 22:
                    poses = e.snapshot()
                    assert all(p["tick"] == 2300 for p in poses)
                    assert poses[0]["bilateral"] and not poses[1]["bilateral"]
                    assert poses[0]["valve_rad"] > .3 and poses[1]["valve_rad"] == 0.
                    assert poses[0]["jaw_left_rad"] < poses[1]["jaw_left_rad"]
                    if repeat:
                        np.testing.assert_allclose(poses[0]["position_m"], contact["position_m"], atol=.005)
                        assert abs(poses[0]["valve_rad"]-contact["valve_rad"]) < .15
                    contact = poses[0]
                    q = e.plant.data.qpos.numpy()
                    for j, pose in enumerate(poses):
                        np.testing.assert_array_equal(pose["position_m"], q[j, :3] + VALVE)
                        np.testing.assert_array_equal(pose["quat_wxyz"], q[j, 3:7])
                        np.testing.assert_array_equal(pose["prop_rad"], q[j, 7:13])
                        assert [pose[k] for k in ("jaw_left_rad", "jaw_right_rad", "valve_rad")] == q[j, 14:].tolist()
                    json.dumps(poses, allow_nan=False)
                if terminal:
                    assert rows[0] == terminal and e.reward.numpy()[0] == 0.
                    assert np.array_equal(e.obs.numpy()[0], terminal_obs)
                elif rows[0]["success"]:
                    terminal = rows[0]
                    terminal_obs = e.obs.numpy()[0].copy()
            json.dumps(rows, allow_nan=False)
            assert terminal and terminal["coverage_deg"] > 84. and terminal["longest_gap_s"] <= .1
            assert terminal["hold_s"] >= 2. and terminal["retreat_m"] >= .5
            assert 85 <= terminal["angle_deg"] <= 95 and 0 < terminal["peak_force_n"] <= 500
            assert all(r["reason"] == "timeout" and r["max_angle_deg"] == 0. for r in rows[1:])
            assert e.terminated.numpy().tolist() == [1, 0, 0]
            assert e.truncated.numpy().tolist() == [0, 1, 1] and not e.active.numpy().any()
            assert pointers == [a.ptr for a in (e.obs, e.reward, e.active, e.terminated, e.truncated)]
            results.append(terminal)
        assert abs(results[0]["angle_deg"]-results[1]["angle_deg"]) < 1.
        assert abs(results[0]["elapsed_s"]-results[1]["elapsed_s"]) < .5
    finally:
        e.close()


@wp.kernel
def _gate(out: wp.array(dtype=int)):
    i = wp.tid()
    s = Record()
    s.loads = wp.vec3(0.5, 0.5, 1.0)
    for j in range(50):
        s = task.purchase(s)
    s.loads = wp.vec3()
    for j in range(50 + int(i == 1) - 2*int(i == 2)):
        s = task.purchase(s)
    if i == 2:
        s.q[16] = wp.radians(60.0)
        s = task.purchase(s)
        s.q[16] = 0.0
        s = task.purchase(s)
    s.loads = wp.vec3(0.5, 0.5, 1.0)
    s.q[16] = wp.radians(90.0)
    s = task.purchase(s)
    s.loads = wp.vec3()
    s.q[0] = -0.5
    s.q[13] = 0.0135
    for j in range(1000):
        if i == 3 and j == 500:
            s.v[15] = wp.radians(6.0)
        else:
            s.v[15] = 0.0
        s = task.purchase(s)
    if i == 4:
        s.fault = 2
    out[i] = int(task.success(s))


def test_consecutive_hold_gap_and_first_passage():
    out = wp.empty(5, dtype=int, device="cuda:0")
    wp.launch(_gate, 5, inputs=[out], device=out.device)
    assert out.numpy().tolist() == [1, 0, 0, 0, 0]


def test_native_guard_veto_and_error_bits():
    """Exercise the production scoring kernel on isolated adverse sample buffers."""
    with wp.ScopedDevice("cuda:0"):
        n = 7
        rows = wp.zeros(n, dtype=Record)
        loads = np.zeros((n, 5), dtype=np.float32)
        loads[:3, 2] = [500., 500.01, .1]
        loads[2, 3] = 1.
        loads[3, 4] = 1.
        overflow = wp.array([0, 0, 0, 0, 1, 0, 0], dtype=int)
        q = np.zeros((n, 17), dtype=np.float32)
        q[:, 3] = 1.
        q[5, 15] = np.nan
        stamps = wp.full(n, .002, dtype=float)
        stamps[6:7].fill_(.004)
        errors = wp.zeros(n, dtype=int)
        velocity = wp.zeros((n, 16), dtype=float)
        wp.launch(task.sample, n, inputs=[
            rows, wp.ones(n, dtype=int), wp.array(loads, dtype=float), wp.array(q, dtype=float),
            velocity, velocity, overflow, wp.zeros(1, dtype=int), 256, stamps, errors,
            wp.empty((0, 100), dtype=Record)])
        assert rows.numpy()["fault"].tolist() == [0, 2, 1, 0, 0, 0, 0]
        assert errors.numpy().tolist() == [0, 0, 0, 4, 2, 8, 16]
