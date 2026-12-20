"""Static finish, waterline, optical registration and raw-observation checks."""
import mujoco as mj
import numpy as np
import pytest

from uuv_mujoco.subsea.pool_faces import pool_from_model
from uuv_mujoco.subsea.pool_finish import corners, finish_frame, paint
from uuv_mujoco.subsea.scene import SceneConfig, build
from uuv_mujoco.subsea.viewer_optics import OpticalView

RESEARCH = "uuv_mujoco/scenes/bluerov2_research_pool_scene.xml"


@pytest.fixture(params=["research", "composed"])
def model(request):
    if request.param == "research":
        return mj.MjModel.from_xml_path(RESEARCH)
    return build(SceneConfig(vehicle="standard", world="pool", tool="none")).model


def test_finish_is_registered_to_world_metres(model):
    pool = pool_from_model(model)
    for face in pool.faces:
        points = corners(pool, face.side)
        i = face.geom_id
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, model.geom_quat[i])
        local = (points - model.geom_pos[i]) @ rot.reshape(3, 3)
        assert np.all(abs(local) <= model.geom_size[i] + 1e-6)
        assert (np.isclose(abs(local), model.geom_size[i]).all(axis=0)).any()
        image = paint(pool, face.side)
        assert image.dtype == np.uint8 and not image.flags.writeable
        assert np.std(image[:, :, 1]) > 12
        assert image is paint(pool, face.side)
    # The end cross and the central stripe lie on the same Y axis in metres.
    floor = paint(pool, "floor")
    h, w = floor.shape[:2]
    assert floor[h//2, w//3:2*w//3, 1].mean() < floor[h//3, w//3:2*w//3, 1].mean() * .7
    assert np.all(corners(pool, "surface")[:, 2] == pool.top)


def test_camera_hit_test_preserves_foreground_and_inputs(model):
    pool = pool_from_model(model)
    rgb = np.full((72, 128, 3), 120, np.uint8)
    depth = np.full(rgb.shape[:2], .85, np.float32)
    depth[25:46, 36:88] = 2.
    prior = depth.copy()
    position = np.array([0., 0., pool.bottom + 2.])
    result = finish_frame(rgb, depth, pool, position, np.eye(3), 55.)
    np.testing.assert_array_equal(result[depth < 1.], rgb[depth < 1.])
    assert np.mean(abs(result[depth == 2.].astype(float) - 120.)) > 15
    assert np.all(rgb == 120)
    np.testing.assert_array_equal(prior, depth)
    # An upward ray can see the underside, but no water surface may obscure a nearer object.
    up = finish_frame(rgb, depth, pool, [0., 0., pool.top-1.], np.diag([1., -1., -1.]), 55.)
    np.testing.assert_array_equal(up[depth < 1.], rgb[depth < 1.])
    assert np.any(up[depth == 2.] != rgb[depth == 2.])


def test_wet_display_never_replaces_raw_rgb_or_metric_depth(model):
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    before = [a.copy() for a in (model.geom_rgba, model.geom_pos, data.qpos, data.xpos)]
    name = "stereo_left" if mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, "stereo_left") >= 0 else "subsea_cam"
    with OpticalView(model, width=192, height=108) as view:
        shown = view.capture(data, name, water="clear")
        raw = view.capture(data, name, wet=False)
        bare = view.capture(data, name, water="clear", materials=False)
    assert shown["spec"]["pool_finish"] is True and bare["spec"]["pool_finish"] is False
    assert raw["wet"] is None and not np.array_equal(shown["wet"], bare["wet"])
    for key in ("rgb", "depth_m"):
        np.testing.assert_array_equal(shown[key], raw[key])
        np.testing.assert_array_equal(shown[key], bare[key])
    for live, old in zip((model.geom_rgba, model.geom_pos, data.qpos, data.xpos), before):
        np.testing.assert_array_equal(live, old)
