import mujoco
import numpy as np
import pytest

from uuv_mujoco.bridge.ros2_dvl_beam_geometry import bottom_track
from uuv_mujoco.subsea.scene import SceneConfig, build


@pytest.mark.parametrize("vehicle", ["standard", "heavy", "scout"])
@pytest.mark.parametrize("sonar", [True, False])
def test_dvl_optional_independent_of_sonar(vehicle, sonar):
    model = build(SceneConfig(vehicle=vehicle, tool="none", world="pool", dvl=False,
                              sonar=sonar, hardware=False, cad=False)).model
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "dvl_site") == -1
    assert (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "echo_site") >= 0) is sonar
    with pytest.raises(ValueError, match="DVL site"):
        bottom_track(model, mujoco.MjData(model))


def test_sensor_velocity_and_loss():
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <geom type="plane" pos="0 0 -3" size="5 5 .1"/>
      <body name="base_link" pos="0 0 -1"><freejoint/>
      <geom type="sphere" size=".05"/><site name="dvl_site" quat="0 1 0 0"/>
      </body></worldbody></mujoco>""")
    data = mujoco.MjData(model)
    data.qvel[:3] = [1., 2., 3.]
    mujoco.mj_forward(model, data)
    ranges, _, reasons = bottom_track(model, data)
    assert all(r > 2. for r in ranges)
    assert reasons == ("ok",) * 4
    jacp = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, None, model.site("dvl_site").id)
    assert np.allclose(data.site_xmat[model.site("dvl_site").id].reshape(3, 3).T @ jacp @ data.qvel, [1., -2., -3.])
    data.qpos[2] = 0.
    mujoco.mj_forward(model, data)
    assert bottom_track(model, data)[2] == ("dry",) * 4
