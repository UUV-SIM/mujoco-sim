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
    assert adapter.contact_data.time == pytest.approx(native.time)

def test_composed_contact_forces_match_native(tmp_path):
    scene=build(SceneConfig(vehicle='heavy',tool='arm',world='pool',cad=False,hardware=False))
    path=tmp_path/'scene.xml';path.write_text(scene.xml)
    model=scene.model
    adapter=NewtonMuJoCoStep(mj,model,path,composed=True)
    native=mj.MjData(model);actual=mj.MjData(model)
    native.qpos[2]=actual.qpos[2]=-4.95
    mj.mj_forward(model,native);mj.mj_forward(model,actual)
    for _ in range(5):
        mj.mj_step(model,native);adapter.mj_step(model,actual)
    assert native.ncon > 0
    assert adapter.contact_data.ncon == native.ncon
    force_a=np.zeros(6);force_b=np.zeros(6)
    for i in range(native.ncon):
        mj.mj_contactForce(model,native,i,force_a)
        mj.mj_contactForce(adapter.contact_model,adapter.contact_data,i,force_b)
        np.testing.assert_allclose(force_a,force_b,rtol=.02,atol=.1)

@pytest.mark.skipif(not (asset_dir() / "catalogue.json").is_file(),
                    reason="Requires locally prepared manufacturer CAD")
def test_cad_hardware_contact_model_is_source(tmp_path):
    scene=build(SceneConfig(vehicle='heavy',tool='arm',world='pipeline',cad=True,hardware=True))
    path=tmp_path/'scene.xml';path.write_text(scene.xml)
    adapter=NewtonMuJoCoStep(mj,scene.model,path,composed=True)
    assert adapter.contact_model is scene.model
    actual=mj.MjData(scene.model); native=mj.MjData(scene.model)
    mj.mj_forward(scene.model,native);mj.mj_forward(scene.model,actual)
    for _ in range(10):
        mj.mj_step(scene.model,native);adapter.mj_step(scene.model,actual)
    np.testing.assert_allclose(actual.qpos,native.qpos,rtol=2e-4,atol=2e-5)
    np.testing.assert_allclose(actual.qvel,native.qvel,rtol=2e-3,atol=2e-4)
