import mujoco
import pytest

from uuv_mujoco.subsea.scene import SceneConfig, build
from uuv_mujoco.bridge.ping360_sim import Ping360Config, Ping360Simulator


@pytest.mark.parametrize("vehicle", ["standard", "heavy", "scout"])
@pytest.mark.parametrize("enabled", [False, True])
def test_configured_ping360_site(vehicle, enabled):
    scene = build(SceneConfig(vehicle=vehicle, tool="none", world="pool", sonar=False,
                              hardware=False, cad=False, live_instruments=True, ping360=enabled))
    model = scene.model
    assert (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ping360_site") >= 0) is enabled
    assert (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "live_ping360_housing") >= 0) is enabled
    if not enabled:
        assert not Ping360Simulator(model, Ping360Config()).active
    else:
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        sensor = Ping360Simulator(model, Ping360Config())
        sample = sensor.update(data, float(data.time))
        assert sample is not None
        assert 0 <= sample.angle_grad < 400
        assert len(sample.profile) >= 200
        assert sample.ping_number >= 1
