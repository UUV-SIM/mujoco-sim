"""Native sensor measurements, time, energy estimates and Ping360 settings."""
from typing import NamedTuple

import json
import math
import os
import struct
import time
import numpy as np

from .ros2_publish_ping360_sample_cache import submerged_profile
from .waterline import surface_at
from .ping360_inbox import PingConfigInbox


_encode = json.JSONEncoder(allow_nan=False, separators=(",", ":")).encode


class _Observation(NamedTuple):
    gyro_bmj: np.ndarray
    dvl_vel_body_bmj: np.ndarray
    imu_sensor_deliveries: tuple
    bar30_sensor_deliveries: tuple


def measurements(owner, state):
    """Yield only delivered IMU, pressure and four-beam DVL measurements."""
    for stream, payload, _ in _measurement_rows(owner, state):
        yield stream, payload


def _store_beams(row, sample):
    """Preserve measured transducer data locally without changing the wire payload."""
    if getattr(sample, "beams", None):
        row.update(beam_ranges_m=[beam.measured_range_m if beam.valid else None for beam in sample.beams],
                   beam_incidence=[float(beam.incidence_cosine) for beam in sample.beams],
                   beam_dropout=[beam.dropout_reason for beam in sample.beams])


def measurement_values(stream, sample, payload=None):
    """Return IMU, Bar30 or DVL fields, updating the supplied payload in place if provided."""
    if payload is None:
        payload = {}
    if stream == "imu":
        payload.update(gyro_rad_s=list(map(float, sample.angular_velocity_rad_s)),
                       accel_m_s2=list(map(float, sample.linear_acceleration_mps2)))
    elif stream == "bar30":
        payload["pressure_pa"] = float(sample.measured_pressure_pa)
    else:
        velocity = sample.measured_velocity_frd_mps
        valid = bool(sample.velocity_valid and velocity is not None
                     and len(velocity) == 3 and np.isfinite(velocity).all())
        alt = sample.altitude_estimate_m
        payload.update(valid=valid, velocity_frd_m_s=list(map(float, velocity)) if valid else None,
                       altitude_m=float(alt) if valid and alt is not None and math.isfinite(alt) else None)
    return payload


def _measurement_rows(owner, state):
    for stream, packets in (
        ("imu", state.imu_sensor_deliveries),
        ("bar30", state.bar30_sensor_deliveries),
        ("dvl", owner._dvl_sensor_new_deliveries),
    ):
        for packet in packets:
            sample = packet.sample
            payload = dict(capture_s=float(packet.capture_time_s), arrival_s=float(packet.arrival_time_s))
            measurement_values(stream, sample, payload)
            yield stream, payload, sample


class SensorPublisher:
    """Local TCP peer. No router, DDS, ROS installation or multicast required."""

    mounted = None
    _overlap_ping = False
    _ping_worker = None

    def __init__(self, owner, port, *, setup=None, arm=None):
        import zenoh

        if not 0 < port < 65536:
            raise ValueError("Invalid Zenoh port")
        if not all((owner._imu_sensor_model_enabled, owner._bar30_sensor_model_enabled,
                    getattr(owner, "sensor_input", None) is not None)):
            raise ValueError("Native sensors require modeled IMU and Bar30")
        if owner._dvl_sensor_model_enabled and owner._dvl_site_id < 0:
            raise ValueError("Enabled A50 has no sensor site")
        if owner._ping360 is not None and not owner._ping360.active:
            raise ValueError("Enabled Ping360 has no sensor site")
        config = zenoh.Config()
        config.insert_json5("listen/endpoints", json.dumps([f"tcp/127.0.0.1:{port}"]))
        config.insert_json5("scouting/multicast/enabled", "false")
        from .simulation_clock import clock_for
        self.clock = clock_for(owner)
        self.count = dict.fromkeys(("imu", "bar30", "dvl", "ping360"), 0)
        self.count.update(dict.fromkeys(("clock", "battery", "ack/ping360", "tool", "echo", "runtime"), 0))
        self.named_samples = {}
        self._assembly = None
        self._pending_ping = None
        self._pending_snapshot = None
        self._stage_native = (owner.enable_sitl and not owner._dvl_device_emulator_enabled
                              and owner.model.opt.timestep <= .0005
                              and os.environ.get("UUV_STAGE_OBSERVATIONS", "0") == "1")
        if owner.enable_sitl:
            print(f"[zenoh] staged_observations={int(self._stage_native)}", flush=True)
        self._battery_due_ns = 0
        self._runtime_due_ns = 0
        self._epoch = -1
        self._inbox = PingConfigInbox()
        self.session = zenoh.open(config)
        try:
            if setup is not None:
                from .assembly_observations import AssemblyObservations, echo_key
                self._assembly = AssemblyObservations(owner.model, setup, arm, self._send, owner=owner,
                                                      seed=getattr(setup, "seed", 0))
                run = os.environ.get("UUV_RUN_ID")
                if run and setup.sonar == "echo":
                    key = echo_key(run)
                    self._echo_query = self.session.declare_queryable(
                        key, lambda query: self._assembly.reply_echo(query, key))
            if getattr(setup, "sensor_mounts", ()):
                from .mounted_sensors import MountedSensors
                self.mounted = MountedSensors(owner, setup, getattr(setup, "seed", 0), self._send)
                self.named_samples = self.mounted.latest
                for mount in self.mounted.mounts:
                    self.count["sensor_" + mount.id] = 0
            self.pub = {k: self.session.declare_publisher("uuv/bluerov2/" + k) for k in self.count}
            self._config_sub = self.session.declare_subscriber(
                "uuv/bluerov2/config/ping360", self._inbox.receive)
        except Exception:
            try:
                if self.mounted is not None:
                    self.mounted.close()
                if self._assembly is not None:
                    self._assembly.close()
            finally:
                self.session.close()
            raise
        print(f"[zenoh] tcp/127.0.0.1:{port} uuv/bluerov2/*", flush=True)

    def _start_ping_worker(self, owner):
        """Start the private scan pipeline once the static calendar has been validated."""
        from .ping360_worker import PingWorker

        if self._ping_worker is not None or owner._ping360 is None or self._overlap_ping:
            raise ValueError("UUV_PING_WORKER requires a single enabled CPU Ping360")
        self._ping_worker = PingWorker(owner.model, self._send_ping)
        print("[zenoh] threaded Ping360 enabled", flush=True)

    def reset_named(self):
        """Discard pending captures and live named samples while preserving topic sequence counters."""
        self._pending_snapshot = self._pending_ping = None
        if self._assembly is not None:
            self._assembly.reset(0.)
        if getattr(self, "live", None) is not None:
            for key in self.count:
                if key.startswith("sensor_"):
                    self.live.plant.measurements.pop(key, None)

    def _send(self, stream, payload):
        payload["seq"] = self.count[stream]
        raw = _encode(payload).encode()
        # A local monotonic timestamp travels outside the public sensor schema.
        self.pub[stream].put(raw, attachment=struct.pack("!Q", time.monotonic_ns()))
        self.count[stream] += 1
        if self.mounted is not None:
            if stream in ("echo", "ping360"):
                self.mounted.delivered(stream, payload)
            elif stream.startswith("sensor_") and getattr(self, "live", None) is not None:
                self.live.plant.measurements[stream] = payload
        if getattr(self, "live", None) is not None and stream in ("imu", "dvl", "bar30", "ping360"):
            self.live.plant.measurements[stream] = dict(
                payload, delivered_s=max(payload["arrival_s"], self.clock.sim_ns * 1.e-9))

    def publish_assembly(self, data):
        """Capture optional payloads directly from the physical state."""
        if getattr(self, "_assembly", None) is not None:
            self._assembly.publish(data, self.count["echo"])

    def publish(self, owner, state, data, general_due):
        """Publish delivered observations and update time, power and sonar on sensor ticks."""
        ack = self._inbox.apply_next(owner) if general_due else None
        self._publish_frame(owner, state, data, general_due, ack)

    def _stage_snapshot(self, owner, state, geometry, sim_t, general_due, due):
        """Preserve the FCU capture while deferring independent observer work one tick."""
        if self._pending_snapshot is not None:
            raise RuntimeError("Cannot overwrite a pending sensor capture")
        # Gyro and velocity can be views into mutable plant memory. The delivery
        # batches are immutable. Geometry belongs to a private, stationary scene.
        observation = _Observation(state.gyro_bmj.copy(), state.dvl_vel_body_bmj.copy(),
                                   state.imu_sensor_deliveries, state.bar30_sensor_deliveries)
        ack = self._inbox.apply_next(owner) if general_due else None
        self._pending_snapshot = owner, observation, geometry, sim_t, general_due, due, ack

    def _flush_snapshot(self):
        from .sensor_snapshot import _advance_a50

        if getattr(self, "_pending_snapshot", None) is None:
            return
        owner, state, geometry, stamp, general_due, due, ack = self._pending_snapshot
        if geometry is not None and geometry.time != stamp:
            raise RuntimeError("Acoustic capture geometry was overwritten")
        self._pending_snapshot = None
        _advance_a50(owner, geometry, stamp, state, due)
        self._publish_frame(owner, state, geometry, general_due, ack)

    def _publish_header(self, owner, ack):
        clock = owner.simulation_clock
        if self._ping_worker is not None:
            self._ping_worker.boundary(clock.epoch, owner._ping360_config)
        self._send("clock", clock.packet())
        if clock.epoch != self._epoch or clock.sim_ns >= self._battery_due_ns:
            self._epoch = clock.epoch
            self._battery_due_ns = clock.sim_ns + 1_000_000_000
            self._send("battery", {**clock.packet(), **owner.battery_state})
            if getattr(self, "runtime_info", None) is not None and getattr(self, "live", None) is None:
                self._send("runtime", dict(self.runtime_info))
        if getattr(self, "live", None) is not None and clock.sim_ns >= self._runtime_due_ns:
            self._runtime_due_ns = clock.sim_ns + 100_000_000
            self._send("runtime", dict(self.runtime_info, mission=self.live.status()))
        if ack is not None:
            self._send("ack/ping360", {**clock.packet(), **ack})

    def _publish_frame(self, owner, state, data, general_due, ack):
        if general_due:
            self._publish_header(owner, ack)
        for stream, payload, sample in _measurement_rows(owner, state):
            if self.mounted is not None:
                self.mounted.delivered(stream, payload, sample)
            payload["lost"] = getattr(owner, f"_{stream}_sensor_missed_capture_count", 0)
            self._send(stream, payload)
            if stream == "dvl" and getattr(self, "live", None) is not None:
                _store_beams(self.live.plant.measurements[stream], sample)
        if general_due and owner._ping360 is not None:
            if self._ping_worker is not None:
                pos = data.site_xpos[owner._ping360.site_id]
                self._ping_worker.submit(data, pos[2] < surface_at(owner, pos, data.time))
            elif (getattr(owner, "enable_sitl", False) and not owner._enable_ros
                    and (not owner._dvl_device_emulator_enabled or self._overlap_ping
                         or getattr(self, "_schedule_ping", False))
                    and data is owner.sensor_input.scene):
                # The private acoustic scene is frozen until the next sensor
                # tick. A50 commands and reports stay immediate. The split CPU
                # schedule also permits one tick of sonar deferral with TCP.
                self._pending_ping = (owner, data, float(data.time))
            else:
                self._ping(owner, data, float(data.time))

    def _sample_ping(self, owner, data, stamp):
        if data.time != stamp:
            raise RuntimeError("Ping360 capture geometry was overwritten")
        journal = getattr(owner, "job_trace", None)
        if journal is not None:
            journal.mask |= journal.PING
            started = time.perf_counter()
        sample = submerged_profile(owner, data, stamp)
        if journal is not None:
            journal.ping = time.perf_counter() - started
        return sample

    def _ping(self, owner, data, stamp):
        sample = self._sample_ping(owner, data, stamp)
        if sample is not None and sample.updated:
            self._send_ping(sample)

    def _send_ping(self, sample):
        packet = dict(capture_s=float(sample.sim_time_s), angle_grad=int(sample.angle_grad),
                      profile=sample.profile.tolist())
        if getattr(self, "clock", None) is not None:
            packet["arrival_s"] = max(packet["capture_s"], self.clock.sim_ns * 1.e-9)
        self._send("ping360", packet)

    def _flush_ping(self):
        """Consume the previous private scene before any update or clock rewind."""
        if self._pending_ping is not None:
            pending, self._pending_ping = self._pending_ping, None
            self._ping(*pending)

    def close(self):
        """Finish any pending capture and close the local peer."""
        try:
            if self._ping_worker is not None:
                self._ping_worker.close()
            self._flush_snapshot()
            self._flush_ping()
        finally:
            if self.mounted is not None:
                self.mounted.close()
            if getattr(self, "_assembly", None) is not None:
                self._assembly.close()
            self.session.close()
        print("[zenoh] sent", self.count, flush=True)
