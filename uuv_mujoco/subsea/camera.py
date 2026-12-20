"""Aligned MuJoCo RGB and metric axial-depth capture from a recorded state."""
from __future__ import annotations

import mujoco
import numpy as np


class Camera:
    """Own an offscreen renderer; caller selects the desired MuJoCo GL backend."""

    def __init__(self, model, width: int, height: int):
        if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int) or width < 1 or height < 1:
            raise ValueError("width and height must be positive integers")
        self.model = model
        self._renderer = mujoco.Renderer(model, height=height, width=width)
        # A single directional shadow map spans the whole 40 m scene. Its
        # texels make false stripes on close pipework and visual fiducials.
        self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self._option = mujoco.MjvOption()
        self._option.sitegroup[:] = 0
        self._option.geomgroup[:] = 1
        self._option.geomgroup[3] = 0
        self._option.geomgroup[5] = 0

    def _scene(self, data, name):
        if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name) < 0:
            raise ValueError(f"camera {name!r} not found")
        self._renderer.update_scene(data, camera=name, scene_option=self._option)

    def _depth(self):
        self._renderer.enable_depth_rendering()
        try:
            return np.array(self._renderer.render(), dtype=np.float32, copy=True)
        finally:
            self._renderer.disable_depth_rendering()

    def capture(self, data, name="subsea_cam"):
        """Return RGB uint8 and aligned axial depth float32 in metres."""
        self._scene(data, name)
        rgb = np.array(self._renderer.render(), dtype=np.uint8, copy=True)
        return rgb, self._depth()

    def depth(self, data, name="subsea_cam"):
        """Return a depth pass for the same camera and state as an RGB capture."""
        self._scene(data, name)
        return self._depth()

    def close(self):
        self._renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
