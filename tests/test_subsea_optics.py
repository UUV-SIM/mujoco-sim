import mujoco
import numpy as np
import pytest

from uuv_mujoco.subsea.optics import camera_intrinsics, underwater


def test_zero_depth_identity_and_output_contract():
    image = np.array([[[0, 127, 255], [12, 34, 56]]], dtype=np.uint8)
    result = underwater(image, np.zeros((1, 2)), 60, lamps=False)
    np.testing.assert_array_equal(result, image)
    assert result.dtype == np.uint8
    assert result is not image


def test_axial_depth_gives_longer_corner_ray():
    image = np.full((5, 5, 3), 255, dtype=np.uint8)
    result = underwater(image, np.full((5, 5), 5.), 90, lamps=False)
    assert result[0, 0, 0] < result[2, 2, 0]
    assert result[2, 2, 0] < result[2, 2, 2]


def test_lamps_are_optional_and_not_applied_to_lit_input():
    image = np.full((31, 31, 3), 80, dtype=np.uint8)
    depth = np.full((31, 31), 2.)
    off = underwater(image, depth, 60, water="dark", lamps=False)
    on = underwater(image, depth, 60, water="dark", lamps=True)
    assert on[15, 15].sum() > off[15, 15].sum()
    np.testing.assert_array_equal(underwater(image, depth, 60, lamps=True, lit_input=True),
                                  underwater(image, depth, 60, lamps=False, lit_input=True))
    np.testing.assert_array_equal(on, underwater(image, depth, 60, water="dark", time_s=4, seed=7))


def test_invalid_inputs():
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    for depth in (np.ones((3, 2)), np.full((2, 3), np.nan), np.full((2, 3), -1.)):
        with pytest.raises(ValueError):
            underwater(image, depth, 60)
    for pose in ({"position": np.ones(3)}, {"rotation": np.eye(3)}):
        with pytest.raises(ValueError, match="position and rotation"):
            underwater(image, np.ones((2, 3)), 60, **pose)
    for fov in (0, 180, float("nan")):
        with pytest.raises(ValueError):
            underwater(image, np.ones((2, 3)), fov)
    with pytest.raises(ValueError):
        underwater(image, np.ones((2, 3)), 60, water="unknown")
    with pytest.raises(TypeError):
        underwater(image.astype(float), np.ones((2, 3)), 60)


def test_camera_intrinsics_and_missing_camera():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><camera name="cam" fovy="90"/></worldbody></mujoco>')
    np.testing.assert_allclose(camera_intrinsics(model, "cam", 8, 4),
                               [[2, 0, 3.5], [0, 2, 1.5], [0, 0, 1]], atol=1e-12)
    with pytest.raises(ValueError, match="not found"):
        camera_intrinsics(model, "missing", 8, 4)


def test_profiles_and_optional_particles_vignette():
    image = np.full((120, 160, 3), 100, dtype=np.uint8)
    depth = np.full((120, 160), 5.)
    outputs = [underwater(image, depth, 60, water=p, lamps=False) for p in ("clear", "coastal", "dark")]
    assert all(not np.array_equal(outputs[i], outputs[j]) for i in range(3) for j in range(i))
    particles = underwater(image, depth, 60, particles=True, seed=4, lit_input=True)
    np.testing.assert_array_equal(particles, underwater(image, depth, 60, particles=True, seed=4, time_s=20, lit_input=True))
    assert not np.array_equal(particles, underwater(image, depth, 60, particles=True, seed=5, lit_input=True))
    vignetted = underwater(image, depth, 60, lamps=False, vignette=.5)
    assert vignetted[0, 0].sum() < outputs[1][0, 0].sum()
    with pytest.raises(ValueError):
        underwater(image, depth, 60, vignette=1.1)


def test_preview_uses_lamp_pose_and_does_not_relight_an_rtx_frame():
    from types import SimpleNamespace

    from uuv_mujoco.subsea.render import wet_frame

    # Camera looks down. Each lamp's +X axis initially points down as well.
    xml = """<mujoco><compiler angle="degree"/><worldbody>
        <camera name="subsea_cam" pos="0 0 -1" fovy="60"/>
        <site name="lamp_left" pos="-.15 0 -1" euler="0 90 0"/>
        <site name="lamp_right" pos=".15 0 -1" euler="0 90 0"/>
        </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    cfg = SimpleNamespace(seed=0, current=(0., 0., 0.))
    def render(**kwargs):
        mujoco.mj_forward(m, d)
        return wet_frame(np.full((15, 15, 3), 90, np.uint8), np.ones((15, 15)),
                         m, d, "subsea_cam", cfg, "coastal", **kwargs)
    off = render(lamps=False)
    assert render()[7, 7].sum() > off[7, 7].sum()
    np.testing.assert_array_equal(render(rtx=True), render(lamps=False, rtx=True))
    m.site_quat[:, 2] *= -1
    np.testing.assert_array_equal(render(), off)
