"""Adverse cases at the common station, mission and Newton boundaries."""
from dataclasses import replace

import mujoco as mj
import numpy as np
import pytest

from uuv_mujoco.assembly_runtime import run_assembly
from uuv_mujoco.station_setup import Setup
from uuv_mujoco.subsea.plant import Plant


def lift_config():
    return replace(Setup("heavy", "gripper", "off", False).scene_config(),
                   fixture="lift", cad=False, hardware=False)


@pytest.mark.parametrize("height,fraction", [(-.1, 1.), (0., .5), (.1, 0.)])
def test_bar_buoyancy_and_drag_follow_immersion(height, fraction):
    plant = Plant(lift_config())
    joint = plant.data.joint("test_bar_free")
    joint.qpos[2] = height
    joint.qvel[0] = .25
    mj.mj_forward(plant.model, plant.data)
    plant._loads()
    expected = np.array([-1.8 * .25**2, 0., .028 * .030 * .160 * 1000 * 9.81])
    np.testing.assert_allclose(plant.data.body("test_bar").xfrc_applied[:3], fraction * expected,
                               atol=1.e-10)


def test_calibrated_profile_rejected_before_scene_build():
    with pytest.raises(ValueError, match="calibrated Standard"):
        run_assembly(Setup(vehicle="scout").scene_config(), None, profile="bluerov2_dfki_calibrated")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_newton_lift_preserves_both_free_joint_frames(device):
    if device == "cuda" and not pytest.importorskip("warp").is_cuda_available():
        pytest.skip("Requires CUDA hardware")

    def run(*, initial_setup, step_setup, **_):
        from sim.runtime.simulation_step_physics import apply_common_step_physics

        data = initial_setup.data
        bar = data.joint("test_bar_free")
        bar.qpos[:] = [.3, -.25, -1.3, .5, -.5, .5, .5]
        bar.qvel[:] = [.12, -.09, .04, .4, .6, -.3]
        mj.mj_forward(initial_setup.model, data)
        for tick in range(20):
            apply_common_step_physics(step_setup.step_runtime, is_paused=False,
                                      thruster_due=tick == 0, thruster_dt=.01,
                                      auto_release_initial_hold=True)
        # Both poses and velocities must survive the first free-joint conversion.
        assert data.time == pytest.approx(.01)
        np.testing.assert_allclose(bar.qpos[:3], [.3012, -.2509, -1.2996], atol=.001)
        assert np.linalg.norm(bar.qpos[3:]) == pytest.approx(1., abs=1.e-5)
        assert abs(bar.qpos[3:] @ [.5, -.5, .5, .5]) > .999
        assert np.dot(bar.qvel[3:], [.4, .6, -.3]) > .1
        assert np.linalg.norm(data.joint("world_joint").qpos[3:]) == pytest.approx(1., abs=1.e-5)
        return data.qpos.copy(), data.qvel.copy(), data.xfrc_applied.copy()

    result = run_assembly(lift_config(), run, device=device)
    if device == "cuda":
        cpu = run_assembly(lift_config(), run, device="cpu")
        for actual, expected in zip(result, cpu, strict=True):
            np.testing.assert_allclose(actual, expected, atol=3.e-5, rtol=2.e-4)


def test_cuda_mirror_uses_resident_arm_and_preserves_link_loads():
    if not pytest.importorskip("warp").is_cuda_available():
        pytest.skip("Requires CUDA hardware")
    cfg = replace(Setup("heavy", "arm", "off", False).scene_config(),
                  cad=False, hardware=False, current=(.15, -.05, 0.))

    def run(*, initial_setup, step_setup, **_):
        from sim.runtime.simulation_step_physics import apply_common_step_physics
        runtime, data = step_setup.step_runtime, initial_setup.data
        device = runtime.mujoco.resident_loads
        assert device
        payload = runtime.payload
        if device:
            assert hasattr(runtime.mujoco.plant.payload, "jaw_targets")
        traces = []
        for i in range(160):
            if i == 10:
                payload.enable()
                payload.arm.command([.15, -.2, .3, -.1], pwm=1100)
            if i == 110:
                payload.stop()
            apply_common_step_physics(runtime, is_paused=False, thruster_due=i % 20 == 0,
                                      thruster_dt=.01, auto_release_initial_hold=True)
            traces.append(np.concatenate((data.qpos, data.qvel, data.ctrl,
                                          data.xfrc_applied[payload.arm.bodies].ravel())))
        if device:
            assert runtime.mujoco.upload_bytes < 1024
        return np.array(traces)

    cpu = run_assembly(cfg, run)
    cuda = run_assembly(cfg, run, device="cuda")
    np.testing.assert_allclose(cuda, cpu, rtol=2.e-3, atol=5.e-4)
