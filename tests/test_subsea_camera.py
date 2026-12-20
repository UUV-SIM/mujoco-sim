import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("MUJOCO_GL") != "egl"
    or os.environ.get("LIBGL_ALWAYS_SOFTWARE") != "1"
    or "mesa" not in os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "").lower(),
    reason="requires explicitly selected Mesa software EGL",
)


def test_rendered_fiducial_reprojection_and_aligned_depth():
    import mujoco

    from uuv_mujoco.subsea.camera import Camera
    from uuv_mujoco.subsea.optics import camera_intrinsics

    width, height = 320, 240
    # Camera local right is world +Y, up is +Z, forward is world -X.
    positions = [(x, y) for y in (-.75, -.25, .25, .75) for x in (-1., -.5, 0., .5, 1.)]
    geoms = ''.join(f'<geom type="sphere" pos="-2 {x} {y + 1}" size=".035" rgba="1 1 1 1" group="4"/>' for x, y in positions)
    xml = f'''<mujoco><visual><global offwidth="320" offheight="240"/><headlight ambient="1 1 1" diffuse="0 0 0"/></visual>
    <worldbody><camera name="subsea_cam" pos="1 0 1" xyaxes="0 1 0 0 0 1" fovy="60"/>
    {geoms}<geom name="proxy" type="box" pos="0 0 1" size=".1 3 3" group="3" rgba="1 0 0 1"/>
    <geom name="water" type="box" pos=".5 0 1" size=".1 3 3" group="5" rgba="0 0 1 1"/>
    </worldbody></mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    k = camera_intrinsics(model, "subsea_cam", width, height)
    with Camera(model, width, height) as camera:
        rgb, depth = camera.capture(data)
        np.testing.assert_allclose(camera.depth(data), depth)
        with pytest.raises(ValueError, match="not found"):
            camera.depth(data, "missing")
    assert rgb.shape == (height, width, 3) and rgb.dtype == np.uint8
    assert depth.shape == (height, width) and depth.dtype == np.float32
    errors = []
    for x, y in positions:
        u, v = k[0, 2] + k[0, 0] * x / 3, k[1, 2] - k[1, 1] * y / 3
        x0, x1 = int(u)-5, int(u)+6
        y0, y1 = int(v)-5, int(v)+6
        patch = rgb[y0:y1, x0:x1].mean(axis=2) > 100
        yy, xx = np.nonzero(patch)
        assert len(xx) > 0
        errors.append(np.hypot(x0 + xx.mean() - u, y0 + yy.mean() - v))
        assert 2.94 < depth[round(v), round(u)] < 3.01
    assert max(errors) < 1.0
