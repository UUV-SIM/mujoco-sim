"""Optional OpenUSD projection of one MuJoCo snapshot. Z up, metres, row matrices."""
from __future__ import annotations

import math
from pathlib import Path

import mujoco as mj
import numpy as np
from pxr import Gf, Sdf, Tf, UsdGeom, UsdLux, UsdShade, Vt

from .geometry import surface_mesh
from .materials import finish, texture_files


def matrices(positions, rotations):
    """Convert local-to-world column rotations to USD row-vector transforms."""
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    result = np.zeros((len(positions), 4, 4), dtype=np.float64)
    result[:, :3, :3] = np.asarray(rotations).reshape(-1, 3, 3).transpose(0, 2, 1)
    result[:, 3, :3] = positions
    result[:, 3, 3] = 1.
    return result


def camera_pose(model, data, name):
    idx = model.camera(name).id
    return matrices(data.cam_xpos[idx], data.cam_xmat[idx])[0]


def _gf(matrix):
    return Gf.Matrix4d(*matrix.ravel().tolist())


def _texture(stage, path, filename, st, scale, bias, rgb):
    shader = UsdShade.Shader.Define(stage, path)
    shader.CreateIdAttr("UsdUVTexture")
    t = Sdf.ValueTypeNames
    shader.CreateInput("file", t.Asset).Set(Sdf.AssetPath(str(filename)))
    shader.CreateInput("sourceColorSpace", t.Token).Set("raw")
    shader.CreateInput("st", t.Float2).ConnectToSource(st)
    shader.CreateInput("scale", t.Float4).Set(Gf.Vec4f(*scale, 1.))
    shader.CreateInput("bias", t.Float4).Set(Gf.Vec4f(*bias, 0.))
    shader.CreateInput("fallback", t.Float4).Set(Gf.Vec4f(*rgb, 1.))
    for axis in ("wrapS", "wrapT"):
        shader.CreateInput(axis, t.Token).Set("repeat")
    return shader.CreateOutput("rgb", t.Float3)


class _Surfaces:
    def __init__(self, stage, root, directory, seed, lamps):
        self.stage, self.root = stage, root
        self.directory, self.seed = Path(directory).resolve(), seed
        self.directory.mkdir(parents=True, exist_ok=True)
        self.materials = {}
        self.lamps = lamps
        UsdGeom.Scope.Define(stage, root + "/Looks")

    def bind(self, mesh, name, color):
        family, scale, roughness, metal = finish(name, color[:3])
        emitted = self.lamps and name.startswith(("lamp_lens_", "guide_light"))
        key = (family, tuple(color), roughness, metal, emitted)
        material = self.materials.get(key)
        if material is None:
            t = Sdf.ValueTypeNames
            path = f"{self.root}/Looks/Finish{len(self.materials)}"
            material = UsdShade.Material.Define(self.stage, path)
            self.materials[key] = material
            shader = UsdShade.Shader.Define(self.stage, path + "/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("roughness", t.Float).Set(roughness)
            shader.CreateInput("metallic", t.Float).Set(metal)
            rgb = [float(max(c, .015)**2.15) for c in color[:3]]
            diffuse = shader.CreateInput("diffuseColor", t.Color3f)
            diffuse.Set(Gf.Vec3f(*rgb))
            if emitted:
                shader.CreateInput("emissiveColor", t.Color3f).Set(Gf.Vec3f(3., 2.8, 2.55))
            if color[3] < 1:
                shader.CreateInput("opacity", t.Float).Set(float(color[3]))
            if family:
                albedo, normal = texture_files(self.directory, family, self.seed)
                reader = UsdShade.Shader.Define(self.stage, path + "/Coords")
                reader.CreateIdAttr("UsdPrimvarReader_float2")
                reader.CreateInput("varname", t.String).Set("st")
                st = reader.CreateOutput("result", t.Float2)
                diffuse.ConnectToSource(_texture(self.stage, path + "/Tint", albedo, st,
                                                 rgb, [0.]*3, [1.]*3))
                tangent = _texture(self.stage, path + "/Relief", normal, st, [2.]*3,
                                   [-1.]*3, [.5, .5, 1.])
                shader.CreateInput("normal", t.Normal3f).ConnectToSource(tangent)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        return scale if family else None


def _surface(stage, model, i, body_path, rgba, materials):
    geom = model.geom(i)
    name = geom.name or f"Shape{i}"
    path = f"{body_path}/g{i}_{Tf.MakeValidIdentifier(name)}"
    mesh = UsdGeom.Mesh.Define(stage, path)
    vertices, faces = surface_mesh(model, i, compact=False)
    faces = np.asarray(faces, dtype=np.int32)
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, geom.quat)
    rotation = rotation.reshape(3, 3)
    points = np.ascontiguousarray(vertices @ rotation.T + geom.pos, dtype=np.float32)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.array([points.min(0), points.max(0)])))
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*map(float, rgba[:3]))])
    repeat = materials.bind(mesh, name, rgba)
    typ = int(model.geom_type[i])
    if typ in (mj.mjtGeom.mjGEOM_SPHERE, mj.mjtGeom.mjGEOM_ELLIPSOID):
        normals = vertices / np.square(geom.size) if typ == mj.mjtGeom.mjGEOM_ELLIPSOID else vertices
        normals = (normals @ rotation.T) / np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, dtype=np.float32)))
        mesh.SetNormalsInterpolation("vertex")
    elif typ == mj.mjtGeom.mjGEOM_CYLINDER:
        # Keep the rim sharp while interpolating radial normals around the pipe.
        corners = vertices[faces]
        caps = np.ptp(corners[:, :, 2], axis=1) == 0.
        normals = corners.copy()
        normals[:, :, 2] = 0.
        normals[caps] = 0.
        normals[caps, :, 2] = np.sign(corners[caps, :, 2])
        normals = normals.reshape(-1, 3) @ rotation.T
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, dtype=np.float32)))
        mesh.SetNormalsInterpolation("faceVarying")
    if repeat:
        # Face-varying projection avoids pinching long pipe and seabed triangles.
        p = points[faces]
        n = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
        dominant = np.abs(n).argmax(axis=1)
        u = np.take_along_axis(p, ((dominant+1) % 3)[:, None, None], axis=2)
        v = np.take_along_axis(p, ((dominant+2) % 3)[:, None, None], axis=2)
        uv = np.concatenate((u, v), axis=2).reshape(-1, 2) / repeat
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                    UsdGeom.Tokens.faceVarying)
        pv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, dtype=np.float32)))


def _illumination(stage, root, model, paths, lamps, water):
    # Exposure-equivalent stage intensities. A nominal LED specification is
    # insufficient for a radiometric calibration of the camera or the housing.
    intensity = {"clear": 1.1, "coastal": .68, "dark": .045}[water]
    sky = UsdLux.DomeLight.Define(stage, root + "/Sky")
    sky.CreateIntensityAttr(220. * intensity)
    sky.CreateColorAttr(Gf.Vec3f(.38, .66, .83))
    sun = UsdLux.DistantLight.Define(stage, root + "/Sun")
    sun.CreateIntensityAttr(1140. * intensity)
    sun.CreateAngleAttr(5.5)
    sun.CreateColorAttr(Gf.Vec3f(.81, .96, 1.))
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-28., 18., 15.))
    if not lamps:
        return
    for name in ("lamp_left", "lamp_right"):
        site = model.site(name)
        parent = int(site.bodyid[0])
        lamp = UsdLux.DiskLight.Define(stage, paths[parent] + "/" + name)
        lamp.CreateRadiusAttr(.020)
        lamp.CreateEnableColorTemperatureAttr(True)
        lamp.CreateColorTemperatureAttr(5700.)
        lamp.CreateNormalizeAttr(False)
        half_angle = 67.5
        solid_angle = 2*math.pi*(1.-math.cos(math.radians(half_angle)))
        lamp.CreateIntensityAttr(1500. / (solid_angle*math.pi*.020**2))
        shaping = UsdLux.ShapingAPI.Apply(lamp.GetPrim())
        shaping.CreateShapingConeAngleAttr(half_angle)
        shaping.CreateShapingConeSoftnessAttr(.68)
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, site.quat)
        # Site +X is boresight and +Z is up. A USD light emits along -Z.
        basis = rot.reshape(3, 3) @ np.array(((0., 0., -1.), (-1., 0., 0.), (0., 1., 0.)))
        UsdGeom.Xformable(lamp).AddTransformOp().Set(_gf(matrices(site.pos, basis)[0]))


class Stage:
    """Author geometry once. Runtime updates carry only body pose matrices."""

    def __init__(self, stage, model, data, directory, *, seed=0, lamps=True, water="coastal"):
        self.usd, self.model = stage, model
        self.root = "/Subsea"
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.Xform.Define(stage, self.root)
        self.paths = [f"{self.root}/b{i}_{Tf.MakeValidIdentifier(model.body(i).name)}"
                      for i in range(model.nbody)]
        self.transforms = []
        for path, matrix in zip(self.paths, matrices(data.xpos, data.xmat)):
            xf = UsdGeom.Xform.Define(stage, path)
            op = xf.AddTransformOp()
            op.Set(_gf(matrix))
            self.transforms.append(op)
        mat = _Surfaces(stage, self.root, directory, seed, lamps)
        self.visible = []
        for i in range(model.ngeom):
            material = int(model.geom_matid[i])
            rgba = model.mat_rgba[material] if material >= 0 else model.geom_rgba[i]
            if rgba[3] > 0 and model.geom_group[i] not in (3, 5):
                _surface(stage, model, i, self.paths[int(model.geom_bodyid[i])], rgba, mat)
                self.visible.append(i)
        _illumination(stage, self.root, model, self.paths, lamps, water)

    def update(self, data, time_code):
        """Write one sample to a portable offline USD animation."""
        for op, matrix in zip(self.transforms[1:], matrices(data.xpos[1:], data.xmat[1:])):
            op.Set(_gf(matrix), time_code)

    def camera(self, data, name, width, height, time_code=None):
        cam = UsdGeom.Camera.Define(self.usd, self.root + "/" + name)
        vertical = 20.955
        fovy = math.radians(self.model.camera(name).fovy[0])
        cam.CreateFocalLengthAttr(vertical / (2 * math.tan(.5*fovy)))
        cam.CreateVerticalApertureAttr(vertical)
        cam.CreateHorizontalApertureAttr(vertical*width/height)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.01, 150.))
        xf = UsdGeom.Xformable(cam)
        previous = xf.GetOrderedXformOps()
        op = previous[0] if previous else xf.AddTransformOp()
        pose = _gf(camera_pose(self.model, data, name))
        if time_code is None:
            op.Set(pose)
        else:
            op.Set(pose, time_code)
        return cam
