"""Compare link forces with the original per-body calculation at each waterline."""
import mujoco
import numpy as np
import pytest

from uuv_mujoco.physics.hydrostatic_fraction_helpers import submerged_fraction_ellipsoid
from uuv_mujoco.subsea.plant import Plant
from uuv_mujoco.subsea.scene import SceneConfig


@pytest.mark.parametrize("kind", ["arm", "gripper"])
def test_link_wrenches_preserve_existing_loads_and_sample_each_body(kind):
    plant = Plant(SceneConfig(world="pool", vehicle="heavy", tool=kind, cad=False, live_instruments=True))
    model, data, arm = plant.model, plant.data, plant.arm
    current = np.array([.1, -.07, .02])
    calls = []

    def height(center, stamp):
        calls.append((center.copy(), stamp))
        return center[2] + .01 * center[0]

    for sample in (height, None):
        data.qvel[:] = np.linspace(-.2, .4, model.nv)
        mujoco.mj_forward(model, data)
        data.xfrc_applied[:] = .1
        expected = data.xfrc_applied.copy()
        for body in arm.bodies:
            wet = 1.
            if sample:
                pos = data.xipos[body]
                wet = submerged_fraction_ellipsoid((pos[2] + .01 * pos[0]) - pos[2],
                                                    arm.immersion_radius[body])
            v = np.empty(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, v, 0)
            rotation = data.xmat[body].reshape(3, 3)
            relative = rotation.T @ (v[3:] - current)
            expected[body, :3] -= wet * (rotation @ (arm.drag_gain[body] * relative * np.abs(relative)))
            expected[body, :3] -= wet * arm.buoyant_mass[body] * model.opt.gravity
            expected[body, 3:] += -.02 * wet * v[:3] * np.abs(v[:3])
        arm.apply(data, current, surface_height=sample)
        np.testing.assert_array_equal(data.xfrc_applied, expected)
    np.testing.assert_array_equal([p for p, t in calls], data.xipos[arm.bodies])
    assert all(t == data.time for p, t in calls)
