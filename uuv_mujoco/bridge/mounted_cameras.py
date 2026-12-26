"""One bounded offscreen job for all configured camera extrinsics."""
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from io import BytesIO
import math

import mujoco
from PIL import Image

from uuv_mujoco.subsea.camera import Camera
from .simulation_clock import MOUNTED_CAMERA_PERIOD_NS, camera_frame_current, to_nanoseconds
from .underwater_camera_render import CameraOpticalPathProjector
from .underwater_camera_sensor_model import (
    UnderwaterCameraSensorModel, UnderwaterOpticsConfig, load_underwater_camera_profile,
)
from .waterline import surface_at


class CameraBatch:
    """Freeze at 5 Hz on the observation clock. Keep GL on its owning thread."""

    period = MOUNTED_CAMERA_PERIOD_NS / 1_000_000_000

    def __init__(self, owner, mounts, seed):
        self.owner = owner
        self.snapshot = mujoco.MjData(owner.model)
        self.job = None
        self.discard = False
        self.next_stamp = self.sequence = 0
        self.devices = []
        profile = load_underwater_camera_profile()
        # OpticalView already applies the water column and lens falloff.
        electronics = replace(profile, optics=UnderwaterOpticsConfig())
        for mount in mounts:
            index = owner.model.camera(mount.name).id
            projector = None
            if mount.camera_mode == "light":
                projector = CameraOpticalPathProjector(
                    width=320, height=180, fovy_degrees=owner.model.cam_fovy[index])
            model = UnderwaterCameraSensorModel(
                profile if projector is not None else electronics, camera_name=mount.name, seed=seed(mount))
            self.devices.append((mount, index, projector, model))
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mounted-camera")
        # Fail setup before the control loop if this host lacks offscreen GL.
        try:
            self.executor.submit(self._open).result()
        except Exception as exc:
            self.executor.shutdown(wait=True)
            self.executor = None
            raise RuntimeError("Mounted cameras require a working MuJoCo offscreen GL backend") from exc

    def _open(self):
        """Share at most one GL context per mode, including mixed layouts."""
        self.renderers = {}
        with ExitStack() as stack:
            for mount, _, _, model in self.devices:
                stack.callback(model.close)
                mode = mount.camera_mode
                if mode in self.renderers:
                    continue
                if mode == "light":
                    view = Camera(self.owner.model, 320, 180)
                else:
                    from uuv_mujoco.subsea.viewer_optics import OpticalView

                    width, height = (960, 540) if mode == "optical-hd" else (320, 180)
                    names = [m.name for m, *_ in self.devices if m.camera_mode == mode]
                    view = OpticalView(self.owner.model, width, height, mounted_names=names)
                self.renderers[mode] = stack.enter_context(view)
            self.resources = stack.pop_all()

    def _render(self, sequence, surfaces):
        scene = self.snapshot
        mujoco.mj_fwdPosition(self.owner.model, scene)
        frames = []
        for (mount, index, projector, model), surface in zip(self.devices, surfaces):
            renderer = self.renderers[mount.camera_mode]
            if projector is None:
                frame = renderer.capture(scene, mount.name, water=mount.camera_water, surface_z_m=surface)
                rgb, _ = model.process(frame["wet"], sequence=sequence)
            else:
                rgb, depth = renderer.capture(scene, mount.name)
                path = projector.project(
                    depth, camera_position_z_m=scene.cam_xpos[index, 2],
                    camera_rotation=scene.cam_xmat[index], water_surface_z_m=surface,
                    max_path_length_m=model.profile.optics.max_optical_path_length_m)
                rgb, _ = model.process(rgb, sequence=sequence, optical_path_length_m=path)
            output = BytesIO()
            Image.fromarray(rgb).save(output, format="JPEG", quality=90)
            frames.append((mount, dict(jpeg=b64encode(output.getvalue()).decode("ascii"),
                                       width=rgb.shape[1], height=rgb.shape[0])))
        return frames

    def advance(self, data, inputs, emit, offline):
        stamp = float(data.time)
        if self.job is not None:
            capture = float(self.snapshot.time)
            if not self.discard and stamp < capture + .02 - 1.e-9:
                return
            if not offline and not self.job.done():
                return
            job, self.job = self.job, None
            frames = job.result()
            if not self.discard and camera_frame_current(capture, to_nanoseconds(stamp)):
                for mount, values in frames:
                    emit(mount, capture, stamp, values)
        if stamp + 1.e-9 < self.next_stamp:
            return
        self.discard = False
        self.snapshot.time = stamp
        for field in ("qpos", "mocap_pos", "mocap_quat"):
            getattr(self.snapshot, field)[:] = getattr(data, field)
        surfaces = [surface_at(self.owner, inputs.motion.position_enu + inputs.rotation @
                               self.owner.model.cam_pos[index], stamp)
                    for _, index, _, _ in self.devices]
        self.job = self.executor.submit(self._render, self.sequence, surfaces)
        self.sequence += 1
        self.next_stamp = (math.floor((stamp + 1.e-9) / self.period) + 1) * self.period

    def reset(self):
        # Fence old frames without waiting on GL or reusing a busy snapshot.
        self.discard = True
        self.next_stamp = self.sequence = 0

    def close(self):
        if self.executor is None:
            return

        try:
            self.executor.submit(self.resources.close).result()
        finally:
            self.executor.shutdown(wait=True)
            self.executor = None
