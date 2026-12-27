"""Read-only visual inventory and a proposed shared comparison camera.

This module never changes an MjModel or computes acoustic or contact physics.
"""
from __future__ import annotations

import math
from functools import lru_cache
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from .pool_faces import pool_from_model
from .pool_finish import finish_frame


def comparison_camera(width: int, height: int) -> dict:
    """Define a virtual FLU reference ahead of the bow for matched comparisons."""
    if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int) or min(width, height) < 1:
        raise ValueError("width and height must be positive integers")
    horizontal = math.radians(70)
    vertical = 2 * math.atan(math.tan(horizontal / 2) * height / width)
    return {"name": "inspection_forward", "parent": "base_link", "position_m": [0.80, 0., 0.04],
            "right_flu": [0., -1., 0.], "up_flu": [0., 0., 1.],
            "horizontal_fov_deg": 70., "vertical_fov_deg": math.degrees(vertical),
            "width": width, "height": height, "exposure": 1.,
            "status": "proposed; requires Core integration"}


def camera_inventory(model, data) -> list[dict]:
    """Return actual world poses and vertical FOV of compiled cameras."""
    result = []
    for i in range(model.ncam):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
        result.append({"name": name, "vertical_fov_deg": float(model.cam_fovy[i]),
                       "position_world_m": data.cam_xpos[i].tolist(),
                       "rotation_world_from_camera": data.cam_xmat[i].reshape(3, 3).tolist()})
    return result


def geometry_inventory(model) -> list[dict]:
    """Inspect render/contact attributes; acoustic participation remains unknown."""
    result = []
    for i in range(model.ngeom):
        result.append({"name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i),
                       "group": int(model.geom_group[i]), "rgba": model.geom_rgba[i].tolist(),
                       "contype": int(model.geom_contype[i]), "conaffinity": int(model.geom_conaffinity[i]),
                       "acoustic": "unknown"})
    return result


@lru_cache(maxsize=5)
def _albedo(family):
    """Reuse the same local material maps as Viser and USD."""
    from PIL import Image
    from .materials import texture_files

    with TemporaryDirectory() as folder:
        path, _ = texture_files(folder, family, 0)
        with Image.open(path) as image:
            return np.asarray(image, np.float32) / 255.


def _surface_light(rgb, depth, labels, model, position, rotation, vfov, stamp, surface_z_m):
    """Project texture and a shallow-water light pattern onto visible surfaces.

    This is a display approximation. No sensor bytes, material IDs or rays
    are written back. The label pass prevents painting vehicle skins as sand.
    """
    from .materials import finish

    h, w = depth.shape
    focal = .5 * h / math.tan(math.radians(vfov) / 2)
    # Comparing against the pybind enum itself invokes Python per pixel.
    valid = (labels[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (depth < 30.)
    row, col = np.nonzero(valid)
    if not len(row):
        return rgb
    ids = labels[row, col, 0]
    distance = depth[row, col]
    rays = np.column_stack(((col-(w-1)*.5)/focal, ((h-1)*.5-row)/focal, -np.ones(len(row))))
    x, y, z = (position + (rays * distance[:, None]) @ rotation.T).T
    # Anchor the material lookup below to world Z even as the water rises.
    submerged_depth = surface_z_m - z
    # Project moving light only to static surfaces under water. The pattern
    # stays fixed in world coordinates as the camera moves.
    static = (model.geom_bodyid[ids] == 0) & (submerged_depth > 0)
    shade = rgb[row, col].astype(np.float32)
    crest = np.sin(x*8.1 + y*3.2 + np.sin(5*y+stamp*.7)) + np.cos(y*7.3-x*2.5-stamp*.4)
    gain = 1 + (.38 * np.exp(-12*crest**2)-.055)*np.exp(-np.maximum(submerged_depth, 0)*.18)
    shade[static] *= gain[static, None]
    for i in np.unique(ids[static]):
        name = model.geom(int(i)).name
        family, repeat, _, _ = finish(name, model.geom_rgba[i, :3])
        if not family:
            continue
        mask = static & (ids == i)
        tile = _albedo(family)
        # Sand lies in XY. Oblique projection also textures vertical piles.
        u, v = x[mask], y[mask]
        if family != "sand":
            u, v = u + z[mask]*.52, v + z[mask]*.84
        ix = np.floor(u * tile.shape[1] / repeat).astype(int) % tile.shape[1]
        iy = np.floor(v * tile.shape[0] / repeat).astype(int) % tile.shape[0]
        modulation = tile[iy, ix] / .82
        fade = np.clip((13. - distance[mask]) / 6., 0., 1.)
        shade[mask] *= 1. + fade[:, None] * (modulation - 1.)
    result = rgb.copy()
    result[row, col] = np.rint(shade).clip(0, 255).astype(np.uint8)
    return result


class OpticalView:
    """Private render passes. Read a synchronized display copy, never advance it.

    Construct and close on the rendering thread. Reuse only for this model.
    The comparison cameras are virtual. Mounted cameras come from MJCF.
    """

    def __init__(self, model, width=640, height=360, *, mounted_names=()):
        self.reference = comparison_camera(width, height)
        self.model = model
        self.mounted_names = frozenset(mounted_names).union(
            ("subsea_cam", "stereo_left", "stereo_right", "jaw_cam", "tool_cam"))
        self.pool = pool_from_model(model)
        self.base = model.body("base_link").id
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = (1, 1, 1, 0, 1, 0)
        self.option.sitegroup[:] = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.renderer.close()

    def _pose(self, data, name):
        spec = dict(self.reference, name=name)
        base = data.xmat[self.base].reshape(3, 3)
        origin = data.xpos[self.base]
        if name in ("inspection_forward", "comparison_observer"):
            if name == "comparison_observer":
                offset = np.array([-1.8, -1.3, .8])
                backward = offset / np.linalg.norm(offset)
                right = np.cross([0., 0., 1.], backward)
                right /= np.linalg.norm(right)
                up = np.cross(backward, right)
                spec["source"] = "external"
            else:
                offset = np.array(self.reference["position_m"])
                right, up, backward = np.array([(0., -1., 0.), (0., 0., 1.), (-1., 0., 0.)])
                spec["source"] = "comparison"
            rotation = base @ np.column_stack((right, up, backward))
            position = origin + base @ offset
            self.renderer.update_scene(data, scene_option=self.option)
            for camera in self.renderer.scene.camera:
                camera.pos[:] = position
                camera.forward[:] = -rotation[:, 2]
                camera.up[:] = rotation[:, 1]
                half = camera.frustum_near * math.tan(math.radians(spec["vertical_fov_deg"]) / 2)
                camera.frustum_bottom, camera.frustum_top = -half, half
                camera.frustum_center = 0.
            # update_scene computed its headlight from the discarded free view.
            # Keep directional fill in the same pose as the two camera frusta.
            for i in range(self.renderer.scene.nlight):
                light = self.renderer.scene.lights[i]
                if light.headlight:
                    light.pos[:] = position
                    light.dir[:] = -rotation[:, 2]
        else:
            index = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if index < 0 or name not in self.mounted_names:
                raise ValueError(f"Unknown mounted camera {name!r}")
            self.renderer.update_scene(data, camera=name, scene_option=self.option)
            position = data.cam_xpos[index]
            rotation = data.cam_xmat[index].reshape(3, 3)
            vfov = float(self.model.cam_fovy[index])
            aspect = spec["width"] / spec["height"]
            spec.update(source="mounted", vertical_fov_deg=vfov,
                        horizontal_fov_deg=math.degrees(2 * math.atan(math.tan(math.radians(vfov) / 2) * aspect)),
                        mount_body=self.model.body(int(self.model.cam_bodyid[index])).name)
        orientation = base.T @ rotation
        spec.update(position_m=(base.T @ (position - origin)).tolist(), right_flu=orientation[:, 0].tolist(),
                    up_flu=orientation[:, 1].tolist(), forward_flu=(-orientation[:, 2]).tolist(),
                    down_deg=math.degrees(math.asin(float(np.clip(orientation[2, 2], -1, 1)))),
                    position_world_m=position.tolist(), rotation_world_from_camera=rotation.tolist())
        return spec, position, rotation

    def capture(self, data, name, *, water="coastal", lamps=True, shadows=True, wet=True, materials=True,
                surface_z_m=0.):
        """Capture co-registered RGB, metric axial depth and optional optical display."""
        from .optics import underwater

        if data.model is not self.model:
            raise ValueError("The render data belongs to another model")
        spec, position, rotation = self._pose(data, name)
        renderer = self.renderer
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = bool(shadows)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        try:
            depth = renderer.render().copy()
        finally:
            renderer.disable_depth_rendering()
        poses = []
        if lamps and spec["source"] == "mounted":
            basis = rotation * (1., -1., -1.)
            for key in ("lamp_left", "lamp_right"):
                idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, key)
                if idx >= 0:
                    axis = data.site_xmat[idx].reshape(3, 3)[:, 0]
                    poses.append(((data.site_xpos[idx] - position) @ basis, axis @ basis))
        # Only the synthetic view has a common synthetic lamp pair. Absent
        # mounted lamp sites are not a reason to invent physical emitters.
        synthetic = lamps and spec["source"] == "comparison"
        spec.update(water=water if wet else None, shadow_pass=bool(shadows), time_s=float(data.time),
                    lamps="virtual pair" if synthetic else "mounted sites" if poses else "off",
                    renderer="MuJoCo raster", depth="axial metres", rtx=False)
        image = None
        spec["pool_finish"] = bool(self.pool and wet and materials)
        if wet:
            source = rgb
            spec["surface_materials"] = bool(materials)
            if materials:
                renderer.enable_segmentation_rendering()
                try:
                    labels = renderer.render()
                finally:
                    renderer.disable_segmentation_rendering()
                if self.pool:
                    ids = np.where(labels[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), labels[:, :, 0], -1)
                    source = finish_frame(rgb, depth, self.pool, position, rotation,
                                          spec["vertical_fov_deg"], labels=ids, surface=False)
                else:
                    source = _surface_light(rgb, depth, labels, self.model, position, rotation,
                                            spec["vertical_fov_deg"], data.time, surface_z_m)
            image = underwater(source, depth, spec["vertical_fov_deg"], water, time_s=float(data.time),
                               lamps=bool(synthetic or poses), lamp_poses=poses or None,
                               particles=True, vignette=.14, position=position, rotation=rotation,
                               surface_z_m=surface_z_m,
                               far_m=self.model.vis.map.zfar*self.model.stat.extent, pool=self.pool)
        return {"rgb": rgb, "depth_m": depth, "wet": image, "spec": spec}


def capture_comparison(model, data, width=640, height=360, *, observer=False, wet=False,
                       water="coastal", lamps=True):
    """Single pass for diagnostics. Use OpticalView to reuse a renderer."""
    name = "comparison_observer" if observer else "inspection_forward"
    with OpticalView(model, width, height) as view:
        result = view.capture(data, name, water=water, wet=wet, lamps=lamps)
        return result["wet" if wet else "rgb"], result["depth_m"], result["spec"]
