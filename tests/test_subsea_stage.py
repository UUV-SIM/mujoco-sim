"""CPU-only checks of USD scene authoring against MuJoCo kinematics."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pxr.Usd")
import mujoco
from pxr import Usd, UsdGeom, UsdLux, UsdShade

from uuv_mujoco.subsea.geometry import surface_mesh
from uuv_mujoco.subsea.stage import Stage


@pytest.fixture
def snapshot():
    xml = '''<mujoco><compiler angle="degree"/><worldbody>
    <body name="vehicle" pos=".2 -.3 -2"><freejoint/>
      <geom name="pipe_test" type="box" pos=".2 .1 .1" euler="20 30 40" size=".2 .1 .15"/>
      <geom name="collision" type="sphere" size=".1" group="3"/>
      <geom name="water" type="box" size=".1 .1 .1" group="5"/>
      <site name="lamp_left" pos=".3 .1 0" euler="20 10 -5"/>
      <site name="lamp_right" pos=".3 -.1 0" euler="0 15 10"/>
      <camera name="subsea_cam" pos=".4 .05 .1" euler="15 -20 35" fovy="65"/>
      <body name="wrist" pos=".2 -.1 -.15"><joint name="wrist_joint" type="hinge" axis="0 1 0"/>
        <geom name="wrist_shape" type="ellipsoid" pos=".1 .04 0" size=".12 .08 .06"/>
      </body>
    </body></worldbody></mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[:3] = [1.2, -.7, -3.1]
    q = np.empty(4)
    mujoco.mju_euler2Quat(q, [.35, -.42, .73], 'xyz')
    data.qpos[3:7] = q
    data.joint('wrist_joint').qpos[0] = .61
    mujoco.mj_forward(model, data)
    return model, data


def world_matrix(prim, time=None):
    if time is None:
        time = Usd.TimeCode.Default()
    return np.asarray(UsdGeom.XformCache(time).GetLocalToWorldTransform(prim))


def test_snapshot_world_transforms_camera_and_lamps(snapshot, tmp_path):
    model, data = snapshot
    doc = Usd.Stage.CreateInMemory()
    scene = Stage(doc, model, data, tmp_path, water='dark')
    assert UsdGeom.GetStageUpAxis(doc) == 'Z'
    assert UsdGeom.GetStageMetersPerUnit(doc) == 1
    assert list(scene.visible) == [0, 3]
    for body in range(model.nbody):
        mat = world_matrix(doc.GetPrimAtPath(scene.paths[body]))
        np.testing.assert_allclose(mat[:3, :3], data.xmat[body].reshape(3, 3).T, atol=1e-7)
        np.testing.assert_allclose(mat[3, :3], data.xpos[body], atol=1e-7)
    cam = scene.camera(data, 'subsea_cam', 640, 480)
    cm = world_matrix(cam.GetPrim())
    np.testing.assert_allclose(cm[:3, :3], data.cam_xmat[0].reshape(3, 3).T, atol=1e-7)
    np.testing.assert_allclose(cm[3, :3], data.cam_xpos[0], atol=1e-7)
    assert cam.GetHorizontalApertureAttr().Get() / cam.GetVerticalApertureAttr().Get() == pytest.approx(4/3)
    assert cam.GetFocalLengthAttr().Get() == pytest.approx(20.955/(2*np.tan(np.deg2rad(65)/2)))
    for name in ('lamp_left', 'lamp_right'):
        site = model.site(name).id
        lamp = UsdLux.DiskLight.Get(doc, scene.paths[int(model.site_bodyid[site])] + '/' + name)
        mat = world_matrix(lamp.GetPrim())
        np.testing.assert_allclose(mat[3, :3], data.site_xpos[site], atol=1e-7)
        np.testing.assert_allclose(-mat[2, :3], data.site_xmat[site].reshape(3, 3)[:, 0], atol=1e-7)
        assert lamp.GetIntensityAttr().Get() > 0
        assert UsdLux.ShapingAPI(lamp).GetShapingConeAngleAttr().Get() == pytest.approx(67.5)
    assert UsdLux.DomeLight.Get(doc, '/Subsea/Sky').GetIntensityAttr().Get() == pytest.approx(220*.045)


def test_geometry_extents_and_material_assets(snapshot, tmp_path):
    model, data = snapshot
    doc = Usd.Stage.CreateInMemory()
    scene = Stage(doc, model, data, tmp_path, lamps=False)
    mesh = UsdGeom.Mesh.Get(doc, scene.paths[model.geom_bodyid[0]] + '/g0_pipe_test')
    points = np.asarray(mesh.GetPointsAttr().Get())
    np.testing.assert_allclose(np.asarray(mesh.GetExtentAttr().Get()), [points.min(0), points.max(0)])
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[0])
    vertices, faces = surface_mesh(model, 0, compact=False)
    expected = vertices @ rot.reshape(3, 3).T + model.geom_pos[0]
    np.testing.assert_allclose(points, expected, atol=1e-7)
    assert len(mesh.GetFaceVertexIndicesAttr().Get()) == 3*len(faces)
    assert UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
    assert len(list(tmp_path.glob('*.png'))) == 2
    for prim in doc.Traverse():
        shader = UsdShade.Shader(prim)
        if shader and shader.GetIdAttr().Get() == 'UsdUVTexture':
            asset = shader.GetInput('file').Get().path
            assert tmp_path in __import__('pathlib').Path(asset).parents
            assert __import__('pathlib').Path(asset).is_file()
    assert not doc.GetPrimAtPath(scene.paths[1] + '/lamp_left')


def test_sampled_usd_pose_and_reprojection(snapshot, tmp_path):
    model, data = snapshot
    doc = Usd.Stage.CreateInMemory()
    scene = Stage(doc, model, data, tmp_path)
    expected = []
    for frame in range(3):
        data.qpos[0] = 1.2 + frame*.13
        data.joint('wrist_joint').qpos[0] = .61 - frame*.2
        mujoco.mj_forward(model, data)
        scene.update(data, frame)
        scene.camera(data, 'subsea_cam', 640, 480, frame)
        expected.append((data.xpos.copy(), data.cam_xpos.copy(), data.cam_xmat.copy()))
    path = tmp_path / 'sample.usda'
    doc.GetRootLayer().Export(str(path))
    reopened = Usd.Stage.Open(str(path))
    wrist = model.body('wrist').id
    for frame, (body_pos, cam_pos, cam_rot) in enumerate(expected):
        t = Usd.TimeCode(frame)
        np.testing.assert_allclose(world_matrix(reopened.GetPrimAtPath(scene.paths[wrist]), t)[3, :3], body_pos[wrist], atol=1e-7)
        cm = world_matrix(reopened.GetPrimAtPath('/Subsea/subsea_cam'), t)
        np.testing.assert_allclose(cm[3, :3], cam_pos[0], atol=1e-7)
        # Project a point with roll using both USD's row transform and MuJoCo's basis.
        world = body_pos[wrist] + np.array([.2, .1, -.4])
        local_usd = (np.r_[world, 1.] @ np.linalg.inv(cm))[:3]
        local_mj = cam_rot[0].reshape(3, 3).T @ (world - cam_pos[0])
        np.testing.assert_allclose(local_usd[:2] / local_usd[2], local_mj[:2] / local_mj[2], atol=1e-8)


@pytest.mark.parametrize(('kind', 'size', 'extent'), [
    ('box', '.2 .3 .4', [.4, .6, .8]),
    ('sphere', '.3', [.6, .6, .6]),
    ('ellipsoid', '.2 .3 .4', [.4, .6, .8]),
    ('cylinder', '.2 .3', [.4, .4, .6]),
    ('capsule', '.2 .3', [.4, .4, 1.]),
])
def test_primitive_mesh_dimensions(kind, size, extent):
    model = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><geom type="{kind}" size="{size}"/></worldbody></mujoco>')
    vertices, faces = surface_mesh(model, 0, compact=False)
    np.testing.assert_allclose(np.ptp(vertices, axis=0), extent, atol=.006)
    np.testing.assert_allclose((vertices.max(axis=0) + vertices.min(axis=0))/2, 0, atol=.006)
    assert np.min(faces) >= 0 and np.max(faces) < len(vertices)


def test_usd_export_time_codes_and_relative_assets(snapshot, tmp_path):
    from uuv_mujoco.subsea.render import _usd

    model, data = snapshot
    class Replay:
        scene = SimpleNamespace(config=SimpleNamespace(seed=3))
        def __init__(self):
            self.model = model
        def seek(self, t):
            data.qpos[0] = 1.2 + t
            data.joint('wrist_joint').qpos[0] = .61 - t
            data.time = t
            mujoco.mj_forward(model, data)
            return data
    replay = Replay()
    args = SimpleNamespace(out=tmp_path, fps=24, no_lamps=False, water='coastal',
                           camera='subsea_cam', width=640, height=480)
    times = np.array([.3, .3 + 1/24, .3 + 2/24])
    assert _usd(replay, args, times) == 'scene.usdc'
    doc = Usd.Stage.Open(str(tmp_path / 'scene.usdc'))
    assert doc.GetTimeCodesPerSecond() == 24
    assert doc.GetEndTimeCode() == 2
    camera = doc.GetPrimAtPath('/Subsea/subsea_cam')
    for frame, t in enumerate(times):
        replay.seek(t)
        np.testing.assert_allclose(world_matrix(camera, Usd.TimeCode(frame))[3, :3], data.cam_xpos[0], atol=1e-7)
    for prim in doc.Traverse():
        shader = UsdShade.Shader(prim)
        if shader and shader.GetIdAttr().Get() == 'UsdUVTexture':
            path = __import__('pathlib').Path(shader.GetInput('file').Get().path)
            assert not path.is_absolute()
            assert (tmp_path / path).is_file()


def test_mesh_vertices_faces_and_camera_pixel_projection(snapshot, tmp_path):
    from uuv_mujoco.subsea.optics import camera_intrinsics

    xml = '''<mujoco><asset><mesh name="cad" vertex="0 0 0 1 0 0 0 1 0 0 0 1"
        face="0 2 1 0 1 3 0 3 2 1 2 3"/></asset><worldbody>
        <geom type="mesh" mesh="cad"/></worldbody></mujoco>'''
    mesh_model = mujoco.MjModel.from_xml_string(xml)
    vertices, faces = surface_mesh(mesh_model, 0, compact=False)
    np.testing.assert_array_equal(vertices, mesh_model.mesh_vert)
    np.testing.assert_array_equal(faces, mesh_model.mesh_face)
    model, data = snapshot
    doc = Usd.Stage.CreateInMemory()
    scene = Stage(doc, model, data, tmp_path)
    scene.camera(data, 'subsea_cam', 640, 480)
    cam = world_matrix(doc.GetPrimAtPath('/Subsea/subsea_cam'))
    k = camera_intrinsics(model, 'subsea_cam', 640, 480)
    rotation = data.cam_xmat[0].reshape(3, 3)
    errors = []
    for y in np.linspace(-.6, .6, 4):
        for x in np.linspace(-.8, .8, 5):
            world = data.cam_xpos[0] + rotation @ np.array([x, y, -3.])
            a = (np.r_[world, 1.] @ np.linalg.inv(cam))[:3]
            b = rotation.T @ (world - data.cam_xpos[0])
            uv_a = np.array([k[0, 2] - k[0, 0]*a[0]/a[2], k[1, 2] + k[1, 1]*a[1]/a[2]])
            uv_b = np.array([k[0, 2] - k[0, 0]*b[0]/b[2], k[1, 2] + k[1, 1]*b[1]/b[2]])
            errors.append(np.linalg.norm(uv_a-uv_b))
    assert max(errors) < 1e-5


@pytest.mark.parametrize("lamps", [False, True])
def test_rtx_writes_world_poses_to_rendered_prims_across_motion(snapshot, tmp_path, lamps):
    from uuv_mujoco.subsea.rtx import _LeafPoses

    model, data = snapshot
    usd = Usd.Stage.CreateInMemory()
    scene = Stage(usd, model, data, tmp_path, lamps=lamps)
    bindings = _LeafPoses(scene)
    calls = []

    def write(paths, attr, values, *, is_matrix=False):
        calls.append((paths, attr, values.copy(), is_matrix))

    for frame in range(2):
        data.qpos[:3] += [.21, -.3, .1]
        mujoco.mju_euler2Quat(data.qpos[3:7], [.21*frame, -.43, .86*frame], "xyz")
        data.joint("wrist_joint").qpos[0] = frame * 1.1
        mujoco.mj_forward(model, data)
        bindings.write(write, data)
        scene.update(data, frame)
        paths, attr, matrices, is_matrix = calls[-1]
        assert attr == "omni:xform" and is_matrix and matrices.dtype == np.float64
        assert len(set(paths)) == len(paths) == (4 if lamps else 2)
        assert set(paths) == {str(p.GetPath()) for p in usd.Traverse()
                              if p.GetTypeName() in ("Mesh", "DiskLight")}
        for path, transform in zip(paths, matrices, strict=True):
            expected = world_matrix(usd.GetPrimAtPath(path), Usd.TimeCode(frame))
            np.testing.assert_allclose(transform, expected, atol=1e-9)
    assert [c[1] for c in calls] == ["omni:resetXformStack", "omni:xform", "omni:xform"]
    assert calls[0][0] == calls[1][0] and calls[0][2].all()
    assert not np.allclose(calls[1][2], calls[2][2])


def test_pipe_normals_are_smooth_on_the_wall_and_flat_on_caps(tmp_path):
    xml = """<mujoco><worldbody>
    <geom name="pipe" type="cylinder" size=".2 .55" euler="12 35 43" pos=".12 .3 -.5"/>
    </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    usd = Usd.Stage.CreateInMemory()
    scene = Stage(usd, m, d, tmp_path, lamps=False)
    pipe = UsdGeom.Mesh.Get(usd, scene.paths[0] + "/g0_pipe")
    assert pipe.GetNormalsInterpolation() == "faceVarying"
    normals = np.asarray(pipe.GetNormalsAttr().Get()).reshape(-1, 3, 3)
    local = normals @ d.geom_xmat[0].reshape(3, 3)
    v, f = surface_mesh(m, 0, compact=False)
    caps = np.ptp(v[f][:, :, 2], axis=1) == 0
    np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1., atol=1e-6)
    np.testing.assert_allclose(local[~caps, :, :2], v[f][~caps, :, :2] / .2, atol=1e-6)
    np.testing.assert_allclose(local[caps, :, 2], np.sign(v[f][caps, :, 2]), atol=1e-6)


@pytest.mark.skipif(os.environ.get("UUV_TEST_NEWTON_RTX") != "1",
                    reason="Run only on an idle RTX device with the optional renderer installed")
def test_gpu_retained_mesh_moves_in_the_image():
    """The CPU transforms can be correct while the rendered object stays frozen."""
    from uuv_mujoco.subsea.rtx import RTX

    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <camera name="still" pos="0 0 0" fovy="48"/>
      <body pos="-.45 0 -2"><freejoint/>
        <geom type="box" size=".20 .17 .08" rgba=".96 .035 .02 1"/>
      </body>
    </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with RTX(model, data, "still", 384, 240, lamps=False, samples=8, warmup=16) as renderer:
        for x in (-.45, .45, -.45):
            data.qpos[0] = x
            mujoco.mj_forward(model, data)
            image = renderer.capture(data).astype(float)
            red = image[:, :, 0] - image[:, :, 1:].max(axis=2)
            y, u = np.where(red > 40)
            assert len(u) > 500
            assert abs(y.mean() - 119.5) < 4
            # Allow for the visible side facet and the finite depth of the box.
            expected_u = 191.5 + 120 / np.tan(np.deg2rad(24)) * x / 2
            assert abs(u.mean() - expected_u) < 6
