"""Newton 1.9 RTX replay. Import only in a dedicated rendering process.

Newton owns the image and OpenUSD stage. It never integrates a second state.
Two small version-specific hooks preserve a rolled optical frame and the
world poses of retained meshes and lights. A different ViewerRTX API must be revalidated.
"""
from __future__ import annotations

from importlib.metadata import version
from tempfile import TemporaryDirectory

import numpy as np


class _LeafPoses:
    """Write world poses to the renderable prims that OVStage actually tracks."""

    def __init__(self, scene):
        from pxr import UsdGeom

        self.paths = []
        local, bodies = [], []
        for body, path in enumerate(scene.paths[1:], 1):
            for prim in scene.usd.GetPrimAtPath(path).GetChildren():
                if prim.GetTypeName() not in ("Mesh", "DiskLight"):
                    continue
                self.paths.append(str(prim.GetPath()))
                bodies.append(body)
                # Mesh vertices already contain their geom offset. Lights have
                # an authored offset and a conversion from site +X to USD -Z.
                local.append(UsdGeom.Xformable(prim).GetLocalTransformation())
        self.bodies = np.asarray(bodies, dtype=np.intp)
        self.local = np.asarray(local, dtype=np.float64).reshape(-1, 4, 4)
        self.reset_pending = True

    def write(self, publish, data):
        from .stage import matrices

        if not self.paths:
            return
        # Rendering-only population can preserve the initial leaf world frame
        # when just a parent Xform moves. Avoid double-applying the parent.
        if self.reset_pending:
            publish(self.paths, "omni:resetXformStack", np.ones(len(self.paths), dtype=np.bool_))
            self.reset_pending = False
        poses = self.local @ matrices(data.xpos, data.xmat)[self.bodies]
        publish(self.paths, "omni:xform", poses, is_matrix=True)


def _viewer_class():
    import newton

    if version("newton") != "1.9.0":
        raise RuntimeError("This full-pose RTX adapter requires Newton 1.9.0")

    class CameraViewer(newton.viewer.ViewerRTX):
        def _compute_camera_matrix(self):
            return self.optical_pose

        def _update_ovrtx_transforms(self):
            super()._update_ovrtx_transforms()
            self.leaf_poses.write(self._write_runtime_attribute, self.state)

    return CameraViewer


class RTX:
    """One synchronous render product and fixed intrinsics per camera."""

    def __init__(self, model, data, camera, width, height, *, water="coastal",
                 lamps=True, seed=0, warmup=12, samples=2):
        import warp as wp

        from .stage import Stage, camera_pose

        if not wp.is_cuda_available():
            raise RuntimeError("Newton RTX requires a visible compatible GPU. Use native for CPU output.")
        if not 1 <= samples <= 128 or not 0 <= warmup <= 256:
            raise ValueError("Invalid render sample count")
        self.name, self.model = camera, model
        self.width, self.height = width, height
        self.warmup, self.samples = warmup, samples
        self._directory = TemporaryDirectory(prefix="subsea-pbr-")
        self.viewer = None
        try:
            viewer = self.viewer = _viewer_class()(
                width=width, height=height, headless=True, fps=30, up_axis="Z",
                environment="none", async_rendering=False,
                render_settings={"omni:rtx:dlss:frameGeneration": ("Bool", False),
                                 "omni:rtx:rt:fractionalOpacity": ("Bool", True)})
            viewer.camera.fov = float(model.camera(camera).fovy[0])
            viewer.camera.near = .01
            viewer.camera.far = 150.
            viewer.state = data
            viewer.optical_pose = camera_pose(model, data, camera)
            viewer.payload = Stage(viewer.stage, model, data, self._directory.name,
                                   seed=seed, lamps=lamps, water=water)
            viewer.leaf_poses = _LeafPoses(viewer.payload)
        except BaseException:
            self.close()
            raise

    def capture(self, data):
        from .stage import camera_pose

        viewer = self.viewer
        if viewer is None:
            raise RuntimeError("RTX capture requires an open viewer")
        viewer.state = data
        viewer.optical_pose = camera_pose(self.model, data, self.name)
        viewer._camera_dirty = True
        for _ in range(self.warmup + self.samples):
            viewer.begin_frame(float(data.time))
            viewer.end_frame()
        self.warmup = 0
        pixels = viewer.get_frame().numpy().copy()
        if pixels.shape != (self.height, self.width, 3) or pixels.dtype != np.uint8:
            raise RuntimeError("Unexpected Newton RTX render product")
        if np.max(pixels) == 0:
            raise RuntimeError("Newton RTX returned a black frame")
        return pixels

    def close(self):
        try:
            if self.viewer is not None:
                self.viewer.close()
                self.viewer = None
        finally:
            self._directory.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
