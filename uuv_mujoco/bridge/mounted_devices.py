"""Independent device models sampling one frozen rigid-body observation."""
from dataclasses import replace
from operator import attrgetter
from typing import Callable, Protocol

import mujoco

import numpy as np

from sim.sensors import SensorCapture, SensorTimingTransportRuntime
from uuv_mujoco.sensor_layout import SensorMount
from .bar30_sensor_model import Bar30SensorModel
from .dvl_a50_sensor_model import A50SensorModel
from .imu_sensor_model import ImuSensorModel
from .ping360_sim import Ping360Simulator
from .rigid_sensors import MountInputs, _cross, specific_force_at
from .ros2_dvl_beam_geometry import bottom_track
from .ros2_dvl_sensor_runtime import sample_velocity
from .ros2_math import rotmat_to_quat_wxyz
from .ros2_math_quat import quat_wxyz_to_rotmat
from .waterline import surface_at
from .zenoh_sensors import measurement_values, _store_beams


Geometry = Callable[[], mujoco.MjData]


class Delivery(Protocol):
    def __call__(self, mount: SensorMount, capture: float, arrival: float,
                 values: dict, valid: bool = True) -> None: ...


class TimedDevice:
    """Use the bridge profile with a private bias process and transport queue."""

    def __init__(self, owner, mount: SensorMount, seed: int):
        self.owner, self.mount, self.seed = owner, mount, seed
        self.offset = np.asarray(mount.position_m)
        self.rotation = quat_wxyz_to_rotmat(np.asarray(mount.quaternion_wxyz))
        self.template = getattr(owner, f"_{mount.kind}_sensor_timing_config")
        config = getattr(owner, f"_{mount.kind}_sensor_model_config")
        self.model = self.model_type(config)
        self.reset()

    def reset(self):
        self.model.reset(self.seed)
        self.timing = None

    def advance(self, inputs: MountInputs, geometry: Geometry, emit: Delivery):
        stamp = inputs.motion.time_s
        if self.timing is None:
            schedule = replace(self.template.schedule, start_time_s=stamp)
            self.timing = SensorTimingTransportRuntime(
                replace(self.template, schedule=schedule, seed=self.seed))
        timing = self.timing
        if not timing.pending_count and stamp + timing.config.schedule.epsilon_s < timing.next_capture_time_s:
            return
        captures = timing.schedule_until(stamp)
        if captures:
            # A sparse caller has one real pose, even when several slots elapsed.
            capture = captures[-1]
            if capture.capture_time_s != stamp:
                capture = replace(capture, capture_time_s=stamp,
                                  device_time_s=timing.config.clock.timestamp(stamp))
            timing.submit(capture, self.sample(inputs, geometry, capture))
        if not timing.pending_count:
            return
        packets = timing.drain_arrived(stamp)
        # Jitter can reorder arrivals within one release. Deliver those
        # together in capture order. A prior release remains a hard fence.
        if len(packets) > 1:
            packets.sort(key=attrgetter("sequence"))
        for packet in packets:
            values = measurement_values(self.mount.kind, packet.payload)
            if self.mount.kind == "dvl":
                _store_beams(values, packet.payload)
            valid = values.pop("valid", True)
            emit(self.mount, packet.capture_time_s, packet.arrival_time_s, values, valid)


class MountedImu(TimedDevice):
    model_type = ImuSensorModel

    def sample(self, inputs: MountInputs, geometry: Geometry, capture: SensorCapture):
        motion = inputs.motion
        w = motion.omega_body
        force = specific_force_at(motion, inputs.rotation, self.offset)
        return self.model.sample(rotmat_to_quat_wxyz(inputs.rotation @ self.rotation),
                                 self.rotation.T @ w, self.rotation.T @ force,
                                 sample_time_s=capture.capture_time_s)


class MountedPressure(TimedDevice):
    model_type = Bar30SensorModel

    def sample(self, inputs: MountInputs, geometry: Geometry, capture: SensorCapture):
        position = inputs.motion.position_enu + inputs.rotation @ self.offset
        pressure = self.owner._estimate_bar30_pressure_pa(
            position, self.owner._ros_bar30_depth_sensor_bias_m, capture.capture_time_s)
        return self.model.sample(pressure, sample_time_s=capture.capture_time_s,
                                 ambient_temperature_c=self.owner._bar30_sensor_ambient_temperature_c)


class MountedDvl(TimedDevice):
    model_type = A50SensorModel

    def sample(self, inputs: MountInputs, geometry: Geometry, capture: SensorCapture):
        scene = geometry()
        pos = scene.site(self.mount.name).xpos
        surface = surface_at(self.owner, pos, capture.capture_time_s)
        ranges, incidence, _ = bottom_track(self.owner.model, scene, self.mount.name,
                                           surface_z=surface, directions=self.model.directions_frd)
        velocity = inputs.rotation.T @ inputs.motion.velocity_enu + _cross(inputs.omega_body, self.offset)
        return sample_velocity(self.model, round(capture.device_time_s * 1e6),
                               self.rotation.T @ velocity, None, ranges, incidence)


class MountedPing:
    def __init__(self, owner, mount: SensorMount, seed: int):
        self.mount, self.owner, self.seed = mount, owner, seed
        self.config = replace(owner._ping360_config, enabled=True, site_name=mount.name,
                              frame_id=mount.name)
        self.reset()

    def reset(self):
        self.sonar = Ping360Simulator(self.owner.model, self.config)
        self.sonar._runtime.rng = np.random.default_rng(self.seed)

    def advance(self, inputs: MountInputs, geometry: Geometry, emit: Delivery):
        stamp = inputs.motion.time_s
        sonar = self.sonar
        if stamp + 1.e-9 < sonar._next_profile_t:
            return
        scene = geometry()
        position = scene.site_xpos[sonar.site_id]
        # Do not backfill elapsed profiles using a later pose.
        sonar._next_profile_t = stamp
        if position[2] >= surface_at(self.owner, position, stamp):
            sonar._next_profile_t += sonar.settings.profile_period_s
            emit(self.mount, stamp, stamp, {}, False)
            return
        sample = sonar.update(scene, stamp)
        if sample is not None and sample.updated:
            emit(self.mount, stamp, stamp, dict(angle_grad=int(sample.angle_grad),
                                                profile=sample.profile.tolist()))
