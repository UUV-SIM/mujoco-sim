"""Composed Newton CPU integration retains the source model's dynamics."""
import numpy as np
import pytest
import mujoco as mj
from physics.newton_mujoco_step import NewtonMuJoCoStep
from uuv_mujoco.subsea.hardware import asset_dir
from uuv_mujoco.subsea.scene import SceneConfig, build

@pytest.mark.parametrize('vehicle,tool,world', [('heavy','arm','pipeline'),('standard','gripper','pool'),('scout','none','reef')])
def test_composed_step_matches_native(tmp_path,vehicle,tool,world):
    scene=build(SceneConfig(vehicle=vehicle,tool=tool,world=world,cad=False,hardware=False))
    path=tmp_path/'scene.xml';path.write_text(scene.xml)
    model=scene.model
    adapter=NewtonMuJoCoStep(mj,model,path,composed=True)
    native=mj.MjData(model); actual=mj.MjData(model)
    mj.mj_forward(model,native);mj.mj_forward(model,actual)
    rng=np.random.default_rng(17)
    for tick in range(25):
        control=rng.uniform(-.1,.1,model.nu)
        native.ctrl[:]=control;actual.ctrl[:]=control
        mj.mj_step(model,native);adapter.mj_step(model,actual)
        np.testing.assert_allclose(actual.qpos,native.qpos,rtol=2e-4,atol=2e-5)
        np.testing.assert_allclose(actual.qvel,native.qvel,rtol=2e-3,atol=2e-4)
    assert adapter.data.time.numpy()[0] == pytest.approx(native.time)

def _floor_impact(tmp_path):
    scene = build(SceneConfig(vehicle="heavy", tool="arm", world="pool", cad=False, hardware=False))
    path = tmp_path / "scene.xml"
    path.write_text(scene.xml)
    return scene.model, path


def _contact_trace(model, path, device):
    adapter = NewtonMuJoCoStep(mj, model, path, composed=True, device=device, graph=device == "cuda")
    data = mj.MjData(model)
    data.qpos[2] = -4.95
    mj.mj_forward(model, data)
    result = []
    for _ in range(5):
        adapter.mj_step(model, data)
        samples = list(adapter.contact_samples())
        assert len(samples) == adapter.contact_count > 0
        forces = {}
        for a, b, _, _, normal in samples:
            pair = tuple(sorted((a, b)))
            forces[pair] = forces.get(pair, 0.) + normal
        result.append((forces, data.qvel.copy()))
    return result, adapter


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_composed_contact_forces_match_native(tmp_path, device):
    if device == "cuda" and not pytest.importorskip("warp").is_cuda_available():
        pytest.skip("CUDA unavailable")
    model, path = _floor_impact(tmp_path)
    source_options = model.opt.disableflags, model.opt.ccd_tolerance, model.opt.timestep
    actual, adapter = _contact_trace(model, path, device)
    assert not adapter.solver.use_mujoco_cpu
    assert (model.opt.disableflags, model.opt.ccd_tolerance, model.opt.timestep) == source_options
    native = mj.MjData(model)
    native.qpos[2] = -4.95
    mj.mj_forward(model, native)
    reference = []
    wrench = np.zeros(6)
    for forces, velocity in actual:
        mj.mj_step(model, native)
        assert native.ncon > 0
        normals = {}
        for i, contact in enumerate(native.contact):
            mj.mj_contactForce(model, native, i, wrench)
            pair = tuple(sorted((contact.geom1, contact.geom2)))
            normals[pair] = normals.get(pair, 0.) + wrench[0]
        assert set(normals) == set(forces)
        for pair, value in normals.items():
            assert forces[pair] == pytest.approx(value, rel=.02, abs=.1)
        np.testing.assert_allclose(velocity, native.qvel, rtol=2.e-3, atol=2.e-4)
        reference.append(sum(normals.values()))
    _check_final_contact_wrenches(adapter, model, native)
    dt = model.opt.timestep
    totals = [sum(forces.values()) for forces, _ in actual]
    assert sum(totals) * dt == pytest.approx(sum(reference) * dt, rel=.001)
    # The first impact dominates the integral. Check rebound separately.
    assert sum(totals[1:]) * dt == pytest.approx(sum(reference[1:]) * dt, rel=.001)


def _check_final_contact_wrenches(adapter, model, native):
    """Match the full fifth-tick wrenches independent of device contact order."""
    import mujoco_warp as mjw
    import warp as wp

    assert adapter.contact_count == native.ncon
    with wp.ScopedDevice(adapter.device):
        ids = wp.array(np.arange(native.ncon, dtype=np.int32), dtype=int)
        forces = wp.empty(native.ncon, dtype=wp.spatial_vector)
        mjw.contact_force(adapter.solver.mjw_model, adapter.data, ids, False, forces)
    values = forces.numpy()
    geom = adapter.data.contact.geom.numpy()[:native.ncon]
    pos = adapter.data.contact.pos.numpy()[:native.ncon]
    unused = np.ones(native.ncon, dtype=bool)
    wrench = np.empty(6)
    for i, contact in enumerate(native.contact):
        candidates = np.flatnonzero(unused & np.all(geom == contact.geom, axis=1))
        assert len(candidates)
        j = candidates[np.argmin(np.linalg.norm(pos[candidates] - contact.pos, axis=1))]
        unused[j] = False
        mj.mj_contactForce(model, native, i, wrench)
        np.testing.assert_allclose(values[j], wrench, rtol=.02, atol=.1)


def test_composed_contact_rebound_matches_cuda(tmp_path):
    if not pytest.importorskip("warp").is_cuda_available():
        pytest.skip("CUDA unavailable")
    model, path = _floor_impact(tmp_path)
    cpu, _ = _contact_trace(model, path, "cpu")
    cuda, _ = _contact_trace(model, path, "cuda")
    for (forces, velocity), (other, speed) in zip(cpu, cuda, strict=True):
        assert set(forces) == set(other)
        for pair, value in forces.items():
            assert other[pair] == pytest.approx(value, rel=.02, abs=.1)
        np.testing.assert_allclose(speed, velocity, rtol=2.e-3, atol=2.e-4)


@pytest.mark.skipif(not (asset_dir() / "catalogue.json").is_file(),
                    reason="Requires locally prepared manufacturer CAD")
def test_cad_hardware_contact_model_is_source(tmp_path):
    scene=build(SceneConfig(vehicle='heavy',tool='arm',world='pipeline',cad=True,hardware=True))
    path=tmp_path/'scene.xml';path.write_text(scene.xml)
    adapter=NewtonMuJoCoStep(mj,scene.model,path,composed=True)
    assert adapter.solver.mj_model is scene.model
    actual=mj.MjData(scene.model); native=mj.MjData(scene.model)
    mj.mj_forward(scene.model,native);mj.mj_forward(scene.model,actual)
    for _ in range(10):
        mj.mj_step(scene.model,native);adapter.mj_step(scene.model,actual)
    np.testing.assert_allclose(actual.qpos,native.qpos,rtol=2e-4,atol=2e-5)
    np.testing.assert_allclose(actual.qvel,native.qvel,rtol=2e-3,atol=2e-4)
