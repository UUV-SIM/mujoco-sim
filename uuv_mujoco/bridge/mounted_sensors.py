"""Per-session observations shared by native Zenoh and finite assembly runs.

The consumer receives (sensor_<id>, packet). Zenoh adds uuv/bluerov2/.
Frames refer to the mounted site or camera. Device sequence numbers are
session-local, and generation changes invalidate all prior measurements.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from typing import Callable

import mujoco
import numpy as np

from uuv_mujoco.sensor_layout import SensorMount, parse_sensor_layout
from .assembly_observations import AssemblyObservations, ECHO_MIN_DELAY
from .mounted_devices import MountedDvl, MountedImu, MountedPing, MountedPressure
from .ros2_math_quat import quat_wxyz_to_rotmat
from .simulation_clock import clock_for


_MODELS = dict(imu=MountedImu, bar30=MountedPressure, dvl=MountedDvl, ping360=MountedPing)
_UNITS = dict(imu={"gyro_rad_s": "rad/s", "accel_m_s2": "m/s^2"},
              bar30={"pressure_pa": "Pa"},
              dvl={"velocity_frd_m_s": "m/s", "altitude_m": "m", "beam_ranges_m": "m",
                   "beam_incidence": "1"},
              ping360={"angle_grad": "grad", "profile": "uint8"},
              echo={"jpeg": "base64 JPEG"}, camera={"jpeg": "base64 JPEG",
                                                     "width": "px", "height": "px"})


def _validate_compiled(owner, setup, mount):
    if mount.role == "primary":
        if ((mount.kind == "dvl" and not (setup.dvl and owner._dvl_sensor_model_enabled))
                or (mount.kind in ("ping360", "echo") and setup.sonar != mount.kind)
                or (mount.kind == "ping360" and owner._ping360 is None)):
            raise ValueError(f"Disabled primary {mount.kind}")
    lookup = owner.model.camera if mount.kind == "camera" else owner.model.site
    try:
        node = lookup(mount.name)
    except KeyError as exc:
        raise ValueError(f"Missing compiled mount {mount.name}") from exc
    if (int(node.bodyid[0]) != owner._base_id
            or not np.allclose(node.pos, mount.position_m, atol=1.e-9, rtol=0)
            or abs(float(node.quat @ mount.quaternion_wxyz)) < 1 - 1.e-10):
        raise ValueError(f"Compiled pose does not match mount {mount.name}")


class MountedSensors:
    """Independent instruments on the existing bridge tick, without a plant step."""

    def __init__(self, owner, setup, seed: int, send: Callable[[str, dict], None], *, offline=False):
        self.owner, self.send, self.offline = owner, send, offline
        self.mounts = parse_sensor_layout(setup.sensor_mounts)
        for mount in self.mounts:
            _validate_compiled(owner, setup, mount)
        self.run = os.environ.get("UUV_RUN_ID", "")
        self.primary = {m.kind: m for m in self.mounts if m.role == "primary"}
        self.latest = {}
        self.sequences = {m.id: 0 for m in self.mounts}
        self.clock = clock_for(owner)
        self.generation = 0
        self.last_stamp = self.start = -1.
        self.inputs = self.scene = self.cameras = None
        self.echoes = []
        self.echo_executor = None
        self.devices = []

        def device_seed(mount):
            # Device order and unrelated additions must not change the draws.
            return int(np.random.SeedSequence(seed, spawn_key=tuple(mount.id.encode())).generate_state(1)[0])

        try:
            cameras = []
            for m in self.mounts:
                if m.kind == "camera":
                    cameras.append(m)
                elif m.role == "primary":
                    continue  # Tap the actual factory delivery, including its latency and loss.
                elif m.kind == "echo":
                    if self.echo_executor is None:
                        self.echo_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mounted-echo")
                    self.echoes.append((m, AssemblyObservations(
                        owner.model, setup, None, partial(self._echo, m), owner=owner,
                        seed=device_seed(m), echo_site=m.name, executor=self.echo_executor)))
                else:
                    self.devices.append(_MODELS[m.kind](owner, m, device_seed(m)))
            if any(isinstance(device, (MountedDvl, MountedPing)) for device in self.devices):
                self.scene = mujoco.MjData(owner.model)
            if cameras:
                from .mounted_cameras import CameraBatch
                self.cameras = CameraBatch(owner, cameras, device_seed)
        except Exception:
            self.close()
            raise
        if "imu" in self.primary:
            owner._mounted_imu_axes = quat_wxyz_to_rotmat(self.primary["imu"].quaternion_wxyz).T
        owner.mounted_sensors = self

    def _emit(self, mount: SensorMount, capture: float, arrival: float,
              values: dict, valid: bool = True):
        previous = self.latest.get(mount.id)
        if (capture < self.start - 1.e-9 or capture > self.last_stamp + 1.e-9
                or (previous is not None and capture <= previous["capture_s"])):
            return False
        packet = dict(id=mount.id, kind=mount.kind, role=mount.role, frame=mount.name,
                      units=_UNITS[mount.kind].copy(), valid=bool(valid), run=self.run,
                      epoch=self.clock.epoch, generation=self.generation, seq=self.sequences[mount.id],
                      delivered_s=max(float(arrival), self.last_stamp),
                      capture_s=float(capture), arrival_s=float(arrival), values=values)
        self.latest[mount.id] = packet
        self.sequences[mount.id] += 1
        self.send("sensor_" + mount.id, packet)
        return True

    def _echo(self, mount, stream, packet):
        return self._emit(mount, packet["capture_s"], packet["arrival_s"],
                          dict(jpeg=packet["jpeg"], profile=packet["profile"]), packet["valid"])

    def delivered(self, stream, packet, sample=None):
        """Map only existing primary deliveries to device names."""
        mount = self.primary.get(stream)
        if mount is None:
            return False
        if stream == "echo":
            return self._echo(mount, stream, packet)
        values = {key: value for key, value in packet.items()
                  if key not in ("seq", "capture_s", "arrival_s", "valid", "lost")}
        if stream == "dvl":
            from .zenoh_sensors import _store_beams
            _store_beams(values, sample)
        return self._emit(mount, packet["capture_s"], packet["arrival_s"], values, packet.get("valid", True))

    def _geometry(self):
        # A phased/worker primary may still own the original acoustic buffers.
        if not self.positioned:
            self.scene.time = self.data.time
            for field in ("qpos", "mocap_pos", "mocap_quat"):
                getattr(self.scene, field)[:] = getattr(self.data, field)
            mujoco.mj_fwdPosition(self.owner.model, self.scene)
            self.positioned = True
        return self.scene

    def reset(self):
        """Fence queued jobs on rewind or an explicit same-clock scene replacement."""
        self.latest.clear()
        self.generation += 1
        # The external mission imager may capture at the reset instant,
        # before the next observer tick. A rewind has already updated the clock.
        self.start = self.clock.sim_ns * 1.e-9
        self.last_stamp = -1.
        for device in self.devices:
            device.reset()
        if self.cameras is not None:
            self.cameras.reset()
        for _, echo in self.echoes:
            echo.reset(0.)
        self.owner.native_sensors.reset_named()

    def advance(self, data, general_due):
        stamp = float(data.time)
        inputs, self.inputs = self.inputs, None
        if inputs is None or inputs.motion.time_s != stamp:
            raise ValueError("Missing or stale mounted sensor pose")
        if stamp < self.last_stamp:
            self.reset()
        if stamp == self.last_stamp:
            return
        if self.last_stamp < 0:
            self.start = min(self.start, stamp) if self.generation else 0.
        self.last_stamp = stamp
        self.positioned, self.data = False, data
        for device in self.devices:
            device.advance(inputs, self._geometry, self._emit)
        if general_due:
            if self.cameras is not None:
                self.cameras.advance(data, inputs, self._emit, self.offline)
            for mount, echo in self.echoes:
                if (self.offline and echo.job is not None
                        and stamp >= echo.snapshot.time + ECHO_MIN_DELAY - 1.e-8):
                    echo.job.result()
                echo.publish(data, self.sequences[mount.id])

    def close(self):
        if self.echo_executor is not None:
            self.echo_executor.shutdown(wait=True, cancel_futures=True)
        if self.cameras is not None:
            self.cameras.close()
        if getattr(self.owner, "mounted_sensors", None) is self:
            self.owner.mounted_sensors = None
            if "imu" in self.primary:
                del self.owner._mounted_imu_axes
