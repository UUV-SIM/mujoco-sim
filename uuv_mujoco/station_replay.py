"""The station's read-only source. No solver, firmware or input transport."""

from base64 import b64encode
import time
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from .actuator_layout import frame_thrust
from .station_setup import Setup
from .station_visual import _jpeg
from .subsea.echo import fan_rgb
from .subsea.session import Session


class Playback:
    """Publish the recording clock, causal instruments and the matching pose."""

    def __init__(self, path, generation=0, clip_key=None):
        self.session = Session(None, None, path)
        self.trace = trace = self.session.replay
        self.scene = trace.scene
        self.setup = Setup.from_scene(self.scene.config, self.session.profile)
        self.arm = self.session.arm
        self.identity = trace.manifest.get("runtime") or {}
        self.run_id = "replay-" + uuid4().hex[:16]
        self.generation = generation
        self.propulsion_names = self.scene.hull.motors
        self.actuators = tuple(trace.model.actuator(i).name for i in range(trace.model.nu))
        self.last_ping = self.echo = None
        self.latest, self.lost = {}, {}
        self.start, self.end = float(trace.times[0]), float(trace.times[-1])
        self.clip = None
        if clip_key:
            from .subsea.clips import load_clip
            self.clip = load_clip(trace.out.parent, clip_key, trace)
            self.start, self.end = self.clip.start, min(self.end, self.clip.end)
        self.position = self.start
        self.playing = False
        self.rate = 1.
        self.wall = time.monotonic()
        self.frame = None
        self.seek_id = 0
        self.sample(self.wall)

    def fresh(self, key):
        return key in self.latest

    def control(self, action, value, now):
        if action == "replay_seek":
            if type(value) not in (int, float) or not self.start <= value <= self.end:
                return
            self.position = value
            self.playing = False
            self.seek_id += 1
        elif action == "replay_rate" and type(value) in (int, float) and value in (.25, .5, 1., 2.):
            self._advance_clock(now)
            self.rate = float(value)
        elif action == "replay_play" and type(value) is bool:
            self._advance_clock(now)
            if value and self.position == self.end:
                self.position = self.start
                self.seek_id += 1
            self.playing = value
        else:
            return
        self.wall = now

    def _advance_clock(self, now):
        if self.playing:
            self.position = min(self.end, self.position + self.rate * max(0., now - self.wall))
            self.playing = self.position < self.end

    def _sonar(self):
        frame = self.session.ping
        if frame is None:
            return
        if frame is not self.last_ping:
            from .bridge.assembly_observations import echo_profile

            jpeg = _jpeg(fan_rgb(frame, width=560, gain_db=8.)) if frame.valid else None
            self.echo = dict(seq=int(frame.sequence), epoch=0, capture_s=frame.capture_s,
                             wave_return_s=frame.arrival_s, arrival_s=self.session.ping_delivery_s,
                             profile=echo_profile(frame), valid=bool(frame.valid),
                             jpeg=b64encode(jpeg).decode() if jpeg else None)
            self.last_ping = frame
        self.latest["echo"] = self.echo

    def sample(self, now):
        trace = self.trace
        self._advance_clock(now)
        self.wall = self.last_frame = now
        t = self.position
        if self.frame is not None and t == self.frame[0]:
            return
        self.session.seek(t - float(trace.times[0]), pause=False)
        data = self.session.data
        # The trace stores a forward-left-up pose. Use the pilot FRD signs for the horizon.
        q = data.joint("world_joint").qpos[3:7]
        self.attitude = (Rotation.from_quat(np.roll(q, -1)).as_euler("xyz", degrees=True)
                         * [1, -1, -1]).tolist()
        self.frame = np.concatenate(([t, data.ncon], data.qpos, data.ctrl))
        self.latest = trace.measurements(t)
        self.latest["clock"] = dict(sim_ns=round(t * 1e9), epoch=0)
        self._sonar()
        if self.setup.tool != "none":
            self.arm.enabled = bool(trace.arrays["enabled"][self.session.row])
            state = self.arm.state(data)
            arrays = trace.arrays
            grip = None
            if "contact_offsets" in arrays and "contacts" in arrays:
                start, end = arrays["contact_offsets"][self.session.row:self.session.row+2]
                fingers = self.arm._finger
                grip = sum(float(force) for a, b, force in arrays["contacts"][start:end]
                           if force > 1.e-6 and (int(a) in fingers or int(b) in fingers))
            state.update(grip_n=grip, joints=np.rad2deg(state["joints"]).tolist(), capture_s=t,
                         targets=np.rad2deg(self.arm.target).tolist())
            self.latest["tool"] = state

    def panel(self, now, can_exit):
        self.sample(now)
        info = self.identity
        index = self.session.row
        demand = self.trace.arrays.get("demand")
        target = None
        if (self.trace.phase(self.position) != "Manual" and demand is not None
                and demand.shape == (len(self.trace.times), len(self.propulsion_names))
                and np.isfinite(demand[index]).all()):
            target = demand[index].tolist()
        row = dict(attitude=self.attitude, demand=target, stamp=now, sim=self.latest["clock"]["sim_ns"], online=True, manual=False,
                   phase="Replay", armed=None, enabled=False, configuring=False, generation=self.generation,
                   engine=info.get("engine", "Recording"), device=info.get("device"), pwm=None,
                   force=frame_thrust(self.frame, self.actuators, self.propulsion_names),
                   playback=dict(start=self.start, end=self.end, position=self.position,
                                 playing=self.playing, rate=self.rate, can_exit=can_exit, phase=self.trace.phase(self.position),
                                 run=info.get("run"), seek_id=self.seek_id,
                                 clip=self.clip.key if self.clip else None))
        imu = self.latest.get("imu")
        row["imu_batch"] = [[imu["capture_s"], imu["gyro_rad_s"], imu["accel_m_s2"]]] if imu else []
        return row
