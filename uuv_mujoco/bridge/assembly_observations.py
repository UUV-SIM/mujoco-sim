"""Optional payload observations on the native sensor clock."""
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import struct

import mujoco
import numpy as np

from .waterline import surface_at

ECHO_MIN_DELAY = .020
ECHO_STAMP = struct.Struct("<QQd")


def echo_profile(frame):
    """Display settings of the capture, including historical imager configurations."""
    config = frame.config
    return dict(range_m=config.range_m, hz=config.hz, fov_deg=config.fov_deg,
                bins=config.bins, beams=config.beams, frequency_khz=config.frequency_khz)


def echo_values(frame):
    """Encode an already modeled ECHO return without issuing another ping."""
    jpeg = None
    if frame.valid:
        from PIL import Image
        from uuv_mujoco.subsea.echo import fan_rgb
        output = BytesIO()
        Image.fromarray(fan_rgb(frame, width=560, gain_db=8.)).save(output, format="JPEG", quality=90)
        jpeg = b64encode(output.getvalue()).decode("ascii")
    return dict(jpeg=jpeg, profile=echo_profile(frame))


def echo_key(run):
    return f"uuv/station/{run}/echo"


def jaw_normal_sum(arm, data):
    """Sum the two finger normal loads once per solved contact, in newtons."""
    return float(sum(force for a, b, _, _, force in arm.solved_contacts(data)
                     if force > 1.e-6 and (a in arm._finger or b in arm._finger)))


class AssemblyObservations:
    def __init__(self, model, setup, arm, send, *, seed=0, owner=None, echo_site=None, executor=None):
        self.owner = owner
        self.epoch = self.lost = 0
        self.model, self.arm, self.send = model, arm, send
        self.next_tool = self.next_echo = 0.0
        self.last_stamp = -1.
        self.captures = 0
        self.on_delivery = None
        self.job = None
        self.executor = executor
        self._owns_executor = executor is None
        self.imager = self.delivered_echo = None
        if echo_site is not None or setup.sonar == "echo":
            from uuv_mujoco.subsea.echo import Imager, EchoConfig
            span = getattr(setup, "echo_range_m", 10.)
            config = EchoConfig.live(seed, site=echo_site or "echo_site", range_m=span,
                                     hz=getattr(setup, "echo_hz", 5.),
                                     mode="near" if span <= 30 else "far")
            self.imager = Imager(model, config)
            self.snapshot = mujoco.MjData(model)
            if self._owns_executor:
                self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="echo")

    def _image(self, sequence, surface, positioned):
        if not positioned:
            mujoco.mj_forward(self.model, self.snapshot)
        frame = self.imager.capture(self.snapshot, sequence, self.epoch, surface_z=surface)
        if self.on_delivery is not None:
            from uuv_mujoco.subsea.survey import Ping
            site = self.imager.site_id
            rotation = self.snapshot.site_xmat[site].reshape(3, 3)
            position = self.snapshot.joint("world_joint").qpos
            self.ping = Ping(frame, self.snapshot.site_xpos[site].copy(),
                             float(np.arctan2(rotation[1, 0], rotation[0, 0])),
                             float(position[1]), float(position[0]), rotation[:2, :2].copy())
        self.captured_echo = frame
        return dict(seq=int(sequence), epoch=self.epoch, valid=frame.valid, capture_s=frame.capture_s,
                    wave_return_s=frame.arrival_s, **echo_values(frame))

    def reply_echo(self, query, key):
        """Copy linear intensity only on demand, outside the physics thread."""
        frame = self.delivered_echo
        if frame is None or not frame.valid or query.payload is None:
            return
        stamp = ECHO_STAMP.pack(frame.epoch, frame.sequence, frame.capture_s)
        if query.payload.to_bytes() == stamp:
            query.reply(key, stamp + frame.intensity.astype("<f4", copy=False).tobytes())

    def _capture(self, data, sequence):
        snapshot = self.snapshot
        snapshot.time = data.time
        for field in ("qpos", "qvel", "mocap_pos", "mocap_quat"):
            getattr(snapshot, field)[:] = getattr(data, field)
        # Freeze the boundary on the simulation thread, including the actual
        # mount point when the surface depends on horizontal position.
        dynamic = getattr(self.owner, "_surface_height_sampler", None) is not None
        if dynamic:
            mujoco.mj_forward(self.model, snapshot)
            surface = surface_at(self.owner, snapshot.site_xpos[self.imager.site_id], snapshot.time)
        else:
            surface = getattr(self.owner, "_water_surface_z", self.imager.config.water_surface_z)
        self.captures += 1
        self.job = self.executor.submit(self._image, sequence, surface, dynamic)

    def reset(self, stamp):
        """Retire the previous scene before its outstanding job can deliver."""
        if self.job is not None:
            self.job.result()
            self.job = None
        self.delivered_echo = None
        self.epoch += 1
        self.lost = 0
        self.last_stamp = self.next_tool = self.next_echo = stamp

    def publish(self, data, sequence):
        stamp = float(data.time)
        if stamp < self.last_stamp:
            self.reset(stamp)
        previous, self.last_stamp = self.last_stamp, stamp
        if self.arm is not None and self.arm.jaws and stamp + 1e-8 >= self.next_tool:
            state = self.arm.state(data)
            state["grip_n"] = jaw_normal_sum(self.arm, data)
            state["joints"] = np.rad2deg(state["joints"]).tolist()
            state["targets"] = np.rad2deg(self.arm.target).tolist() if self.arm.joints else []
            self.send("tool", dict(capture_s=stamp, **state))
            self.next_tool = (int((stamp + 1e-8) * 20) + 1) / 20
        if self.imager is None:
            return
        hz = self.imager.config.hz
        if self.job is not None and self.job.done():
            packet = self.job.result()
            age = stamp - packet["capture_s"]
            # At the propagation limit the first tick that can release the
            # frame may also be the next capture tick. Never extend this
            # exception past a missed return tick or a gap in sensor polling.
            wave = packet["wave_return_s"]
            first_return = (previous + 1.e-8 < wave <= stamp + 1.e-8
                            and stamp - wave < getattr(self.owner, "sensor_dt", .01))
            if age + 1.e-8 >= 1 / hz and not first_return:
                self.lost += 1
                self.job = None
            elif age + 1.e-8 >= ECHO_MIN_DELAY and stamp + 1.e-8 >= wave:
                arrival = max(stamp, wave)  # Keep roundoff out of the wire and replay ordering.
                self.delivered_echo = self.captured_echo
                self.send("echo", dict(packet, arrival_s=arrival, lost=self.lost))
                sequence += 1  # A capture on this tick follows the packet just sent.
                if self.on_delivery is not None:
                    self.on_delivery(self.ping, arrival)
                self.job = None
        if self.job is None and stamp + 1e-8 >= self.next_echo:
            self.lost += int((stamp + 1.e-8 - self.next_echo) * hz)
            self._capture(data, sequence)
            self.next_echo = (int((stamp + 1e-8) * hz) + 1) / hz

    def close(self):
        if self._owns_executor and self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
