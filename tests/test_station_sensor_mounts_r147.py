"""Check the Standard pressure site at both sides of the scene layout boundary."""
import numpy as np
import pytest

from uuv_mujoco.physics.r147 import LIVE_PROFILE, REPLAY_PROFILES
from uuv_mujoco.sensor_layout import SensorMount
from uuv_mujoco.station_setup import Setup
from uuv_mujoco.subsea import scene
from uuv_mujoco.subsea.mission_runtime import open_mission


PRIMARY = SensorMount("bar30_1", "bar30", (.1, 0., .08), (1., 0., 0., 0.), "primary")


@pytest.mark.parametrize("profile", [LIVE_PROFILE, *sorted(REPLAY_PROFILES)])
def test_layout_cannot_mask_a_changed_factory_pressure_site(monkeypatch, profile):
    attach = scene.hardware.attach

    def tamper(root, base, config):
        attach(root, base, config)
        base.find("site[@name='bar30_site']").set("pos", "0 0 0")

    monkeypatch.setattr(scene.hardware, "attach", tamper)
    config = Setup(sensor_mounts=(PRIMARY,)).scene_config()
    with pytest.raises(ValueError, match="factory bar30_site position changed"):
        scene.build(config, profile=profile)


def _pressure_run(device, mounts):
    setup = Setup(sensor_mounts=mounts)
    profile = setup.resolve_profile(None, "newton-mujoco", device)
    assert profile == LIVE_PROFILE
    with open_mission(setup.scene_config(), engine="newton-mujoco", device=device,
                      physics_profile=profile) as plant:
        assert plant.identity["profile"] == LIVE_PROFILE
        assert plant.identity["device_actual"] == ("cuda:0" if device == "cuda" else "cpu")
        assert plant.wrench_runtime.cpu_fluid.params.name == LIVE_PROFILE
        site = plant.model.site("bar30_site")
        np.testing.assert_array_equal(site.pos, PRIMARY.position_m if mounts else (-.15, .04, .0925))
        plant.enable()
        plant.demand[:] = [4., -3., 2., -1., 3., 2.]
        trace = []
        for _ in range(80):
            plant.step()
            d = plant.data
            trace.append(np.r_[d.qpos, d.qvel, d.ctrl, d.xfrc_applied[plant.wrench_runtime.base_id]])
        assert np.max(np.abs(d.ctrl)) > .01
        assert np.linalg.norm(trace[-1][-6:]) > 0.
        pressure = plant.measurements["bar30"]
        if mounts:
            sample = plant.measurements["sensor_" + PRIMARY.id]
            assert sample["valid"] and sample["frame"] == "bar30_site"
            assert sample["capture_s"] == pressure["capture_s"]
            assert sample["values"]["pressure_pa"] == pressure["pressure_pa"]
        else:
            assert not plant.observer.named_samples
        return np.array(trace), pressure, plant.scene.digest


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_standard_live_primary_changes_pressure_only(device):
    if device == "cuda" and not pytest.importorskip("warp").is_cuda_available():
        pytest.skip("Requires CUDA hardware")
    stock, original, digest = _pressure_run(device, ())
    moved, reading, changed = _pressure_run(device, (PRIMARY,))
    assert changed != digest
    np.testing.assert_array_equal(moved, stock)
    assert original["capture_s"] == reading["capture_s"]
    # Same seed and first capture, 12.5 mm deeper in fresh water. Allow one pressure bin.
    assert reading["pressure_pa"] - original["pressure_pa"] == pytest.approx(1000. * 9.81 * .0125, abs=20.)
