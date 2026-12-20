import math

import mujoco
import pytest

from uuv_mujoco.subsea.viewer_optics import camera_inventory, comparison_camera, geometry_inventory


def test_comparison_camera_uses_horizontal_fov():
    descriptor = comparison_camera(1600, 900)
    assert descriptor["vertical_fov_deg"] == pytest.approx(2 * math.degrees(math.atan(math.tan(math.radians(35)) * 9 / 16)))
    assert descriptor["right_flu"] == [0, -1, 0]
    with pytest.raises(ValueError):
        comparison_camera(0, 900)


def test_inventory_reads_compiled_model():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><camera name="cam" fovy="50.53"/><geom name="coral" type="sphere" size=".1" contype="0" conaffinity="0"/></body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert camera_inventory(model, data)[0]["vertical_fov_deg"] == pytest.approx(50.53)
    coral = geometry_inventory(model)[0]
    assert (coral["contype"], coral["conaffinity"], coral["acoustic"]) == (0, 0, "unknown")


def test_capture_comparison_preserves_model_and_state():
    import numpy as np
    from uuv_mujoco.subsea.viewer_optics import capture_comparison
    model = mujoco.MjModel.from_xml_string('''<mujoco><visual><global offwidth="64" offheight="64"/></visual><worldbody><body name="base_link"><geom type="sphere" size=".1"/></body><geom type="box" pos="2 0 0" size=".2 .2 .2"/></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    original = data.xpos.copy()
    rgb, depth, spec = capture_comparison(model, data, 64, 64)
    assert rgb.shape == (64, 64, 3)
    assert depth.shape == (64, 64)
    assert np.isfinite(depth).all()
    assert np.array_equal(data.xpos, original)
    assert spec["name"] == "inspection_forward"


def test_capture_observer_and_wet_are_distinct():
    import numpy as np
    from uuv_mujoco.subsea.viewer_optics import capture_comparison
    model = mujoco.MjModel.from_xml_string('''<mujoco><visual><global offwidth="64" offheight="64"/></visual><worldbody><body name="base_link" pos="0 0 -2"><geom type="sphere" size=".1" rgba="1 0 0 1"/></body><geom type="box" pos="2 0 -2" size=".2 .2 .2"/></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rgb, depth, _ = capture_comparison(model, data, 64, 64)
    wet, depth_wet, _ = capture_comparison(model, data, 64, 64, wet=True)
    observer, _, _ = capture_comparison(model, data, 64, 64, observer=True)
    assert np.array_equal(depth, depth_wet)
    assert not np.array_equal(rgb, wet)
    assert not np.array_equal(rgb, observer)


def test_rgb_excludes_otherwise_opaque_proxy_and_observer_axes_match():
    import numpy as np
    from uuv_mujoco.subsea.viewer_optics import capture_comparison
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <body name="base_link"><geom type="sphere" size=".1"/></body>
        <geom type="box" group="3" pos="1.2 0 0" size=".05 .3 .3"/>
        <geom type="box" group="4" pos="2 0 0" size=".2 .2 .2"/>
        </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    _, depth, spec = capture_comparison(model, data, 96, 54)
    assert depth[27, 48] == pytest.approx(1.8 - spec['position_m'][0], abs=.002)
    _, _, pose = capture_comparison(model, data, 96, 54, observer=True)
    up, right = np.asarray(pose['up_flu']), np.asarray(pose['right_flu'])
    back = np.cross(right, up)
    np.testing.assert_allclose(back, np.asarray(pose['position_m']) / np.linalg.norm(pose['position_m']))


def test_both_real_pool_cameras_explicitly_differ():
    import numpy as np
    from uuv_mujoco.pilot import SCENE
    from uuv_mujoco.subsea.scene import SceneConfig, build
    from uuv_mujoco.subsea.viewer_optics import OpticalView
    research = mujoco.MjModel.from_xml_path(str(SCENE))
    composed = build(SceneConfig(world='pool', vehicle='standard', tool='none', sonar=False, cad=False)).model
    for model, name, pitch, vertical in [(research, 'stereo_left', 0, 70), (composed, 'subsea_cam', 10, 50.53)]:
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        pose = data.qpos.copy()
        with OpticalView(model, 160, 90) as view:
            frame = view.capture(data, name)
            assert frame['spec']['vertical_fov_deg'] == pytest.approx(vertical)
            assert frame['spec']['down_deg'] == pytest.approx(pitch, abs=.01)
            assert frame['spec']['horizontal_fov_deg'] > vertical
            assert frame['spec']['source'] == 'mounted'
            assert frame['depth_m'].shape == (90, 160)
            assert np.isfinite(frame['depth_m']).all()
            assert not np.array_equal(frame['rgb'], frame['wet'])
            np.testing.assert_array_equal(data.qpos, pose)
            with pytest.raises(ValueError):
                view.capture(data, 'missing_camera')


def test_surface_pass_changes_only_optical_product():
    import numpy as np
    from uuv_mujoco.subsea.viewer_optics import OpticalView
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <body name="base_link" pos="0 0 -3"><geom type="sphere" size=".1"/></body>
        <geom name="pipe_main" type="box" pos="2 0 -3" size=".2 2 2"/>
        </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with OpticalView(model, 160, 90) as view:
        flat = view.capture(data, 'inspection_forward', materials=False)
        textured = view.capture(data, 'inspection_forward', materials=True)
        again = view.capture(data, 'inspection_forward', materials=True)
    for key in ('rgb', 'depth_m'):
        np.testing.assert_array_equal(flat[key], textured[key])
    np.testing.assert_array_equal(again['wet'], textured['wet'])
    assert np.mean(np.abs(flat['wet'].astype(float)-textured['wet'])) > 1.
