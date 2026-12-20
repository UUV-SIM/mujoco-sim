"""One bounded offscreen job for all configured camera extrinsics."""
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import math

import mujoco
from PIL import Image

from uuv_mujoco.subsea.camera import Camera
from .underwater_camera_render import CameraOpticalPathProjector
from .underwater_camera_sensor_model import UnderwaterCameraSensorModel, load_underwater_camera_profile
from .waterline import surface_at


class CameraBatch:
    """Freeze at 5 Hz on the observation clock. Keep GL on its owning thread."""

    period = .2

    def __init__(self, owner, mounts, seed):
        self.owner = owner
        self.snapshot = mujoco.MjData(owner.model)
        self.job = None
        self.next_stamp = self.sequence = 0
        self.devices = []
        profile = load_underwater_camera_profile()
        for mount in mounts:
            index = owner.model.camera(mount.name).id
            projector = CameraOpticalPathProjector(
                width=320, height=180, fovy_degrees=owner.model.cam_fovy[index])
            model = UnderwaterCameraSensorModel(profile, camera_name=mount.name, seed=seed(mount))
            self.devices.append((mount, index, projector, model))
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mounted-camera")
        # Fail setup before the control loop if this host lacks offscreen GL.
        try:
            self.renderer = self.executor.submit(Camera, owner.model, 320, 180).result()
        except Exception as exc:
            self.executor.shutdown(wait=True)
            self.executor = None
            raise RuntimeError("Mounted cameras require a working MuJoCo offscreen GL backend") from exc

    def _render(self, sequence, surfaces):
        scene = self.snapshot
        mujoco.mj_fwdPosition(self.owner.model, scene)
        frames = []
        for (mount, index, projector, model), surface in zip(self.devices, surfaces):
            rgb, depth = self.renderer.capture(scene, mount.name)
            path = projector.project(
                depth, camera_position_z_m=scene.cam_xpos[index, 2],
                camera_rotation=scene.cam_xmat[index], water_surface_z_m=surface,
                max_path_length_m=model.profile.optics.max_optical_path_length_m)
            rgb, _ = model.process(rgb, sequence=sequence, optical_path_length_m=path)
            output = BytesIO()
            Image.fromarray(rgb).save(output, format="JPEG", quality=90)
            frames.append((mount, dict(jpeg=b64encode(output.getvalue()).decode("ascii"),
                                       width=320, height=180)))
        return frames

    def advance(self, data, inputs, emit, offline):
        stamp = float(data.time)
        if self.job is not None:
            capture = float(self.snapshot.time)
            if stamp < capture + .02 - 1.e-9 or not (offline or self.job.done()):
                return
            frames = self.job.result()
            self.job = None
            if stamp - capture < self.period:
                for mount, values in frames:
                    emit(mount, capture, stamp, values)
        if stamp + 1.e-9 < self.next_stamp:
            return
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
        if self.job is not None:
            self.job.result()
            self.job = None
        self.next_stamp = self.sequence = 0

    def close(self):
        if self.executor is None:
            return

        def release():
            self.renderer.close()
            for _, _, _, model in self.devices:
                model.close()

        try:
            self.executor.submit(release).result()
        finally:
            self.executor.shutdown(wait=True)
            self.executor = None
