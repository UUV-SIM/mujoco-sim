"""Collect the station's modeled packets without a transport or controller."""
import numpy as np


class AssemblyObserver:
    """Own the sensor models and deterministic queues for one offline world."""

    def __init__(self, model, setup, seed, *, arm=None, device_sample=None, send=None, mission=False):
        from bridge.assembly_observations import AssemblyObservations
        from bridge.ros2_dvl_sensor_runtime import reset_dvl_sensor_runtime
        from bridge.ros2_imu_bar30_sensor_runtime import reset_imu_bar30_sensor_runtime
        from bridge.sensor_runtime import SensorRuntime

        self.send = send
        self.mission = mission
        self.echo_sequence = 0
        self.measurements = {}
        self.measurement_sequences = dict.fromkeys(("imu", "bar30", "dvl", "ping360"), 0)
        self.packets = {name: [] for name in ("imu", "bar30", "dvl", "ping360", "echo", "tool")}
        self.runtime = sensor = SensorRuntime(
            model, lambda *_: None, sensor_hz=100., enable_sitl=False,
            enable_ping360=setup.sonar == "ping360", enable_dvl=setup.dvl)
        try:
            seeds = np.random.SeedSequence(seed).generate_state(5)
            sensor._imu_sensor_seed, sensor._bar30_sensor_seed, sensor._dvl_sensor_seed = map(int, seeds[:3])
            reset_imu_bar30_sensor_runtime(sensor)
            if setup.dvl:
                reset_dvl_sensor_runtime(sensor)
            if sensor._ping360 is not None:
                sensor._ping360.rng = np.random.default_rng(seeds[3])
            sensor.sensor_input.device_sample = device_sample
            # The mission already owns one EchoClock and the arm telemetry.
            self.assembly = None if mission else AssemblyObservations(
                model, setup, arm, self._send, seed=int(seeds[4]), owner=sensor)
            sensor.native_sensors = self
        except Exception:
            sensor.shutdown()
            raise

    def _send(self, name, packet):
        if name == "echo":
            self.echo_sequence += 1
        if self.send is not None:
            self.send(name, packet)
        elif not self.mission:
            self.packets[name].append(packet)

    def _deliver(self, name, packet, stamp):
        self.measurements[name] = dict(packet, seq=self.measurement_sequences[name], delivered_s=float(stamp))
        self.measurement_sequences[name] += 1
        self._send(name, packet)

    def publish(self, owner, state, data, general_due):
        from bridge.zenoh_sensors import _measurement_rows, _store_beams
        from bridge.ros2_publish_ping360_sample_cache import submerged_profile

        for name, packet, sample in _measurement_rows(owner, state):
            self._deliver(name, packet, data.time)
            if name == "dvl":
                _store_beams(self.measurements[name], sample)
        if general_due and owner._ping360 is not None:
            sample = submerged_profile(owner, data, data.time)
            if sample is not None and sample.updated:
                packet = dict(capture_s=float(sample.sim_time_s), arrival_s=float(data.time),
                              angle_grad=int(sample.angle_grad), profile=sample.profile.tolist())
                self._deliver("ping360", packet, data.time)

    def advance(self, data):
        """Advance modeled IMU/Bar30/A50 clocks on the offline mission step."""
        from .sensor_snapshot import publish_snapshot

        owner = self.runtime
        source = getattr(owner, "sensor_input", None)
        if source is not None:
            source.capture(data)
        snapshot = owner._build_and_send_sitl_sensor_snapshot(data)
        if snapshot is None:
            return
        publish_snapshot(owner, data, float(data.time), snapshot, general_due=True)

    def publish_assembly(self, data):
        # Offline replay may outrun the imaging thread. Wait only at the
        # modeled delivery tick, preserving the live image and capture pose.
        a = self.assembly
        if a is None:
            return
        if a.job is not None and data.time >= a.snapshot.time + .02 - 1.e-8:
            a.job.result()
        a.publish(data, self.echo_sequence)

    def close(self):
        if self.assembly is not None:
            self.assembly.close()


class BatchObservations:
    """Sample only at the offline 100 Hz boundary, with per-world delivery queues."""

    def __init__(self, plant, setup, indices, seeds, send, actuator):
        import mujoco
        import warp as wp

        self.plant, self.setup = plant, setup
        self.indices, self.seeds, self.send = indices, seeds, send
        self.records = [None] * plant.worlds
        self.data = mujoco.MjData(plant.model)
        # The resident solver never integrates the visual-only propeller phase.
        # Match live host snapshots without changing a physical joint.
        self.actuator = actuator
        self.phase = np.zeros((plant.worlds, plant.motors.nu))
        self.sign = np.array([actuator.prop_spin_sign.get(n, 1.) for n in plant.motors.names])
        sources = {name: getattr(plant.data, name) for name in ("qpos", "qvel", "qacc", "ctrl")}
        sources.update(mounts=plant.mount_samples, ticks=plant.ticks, errors=plant.errors, rpm=plant.motors.rpm)
        if plant.payload is not None:
            sources.update(targets=plant.payload.targets, commands=plant.payload.commands)
        self.host = {}
        self.copies = []
        for name, source in sources.items():
            target = wp.empty_like(source, device="cpu", pinned=True)
            self.host[name] = target.numpy().reshape(plant.worlds, -1)
            self.copies.append((target, source))
        try:
            for world in range(plant.worlds):
                self.reset(world)
        except Exception:
            self.close()
            raise

    def reset(self, world):
        from functools import partial
        from uuv_mujoco.subsea.arm import Arm

        if self.records[world] is not None:
            self.records[world].runtime.shutdown()
        self.phase[world].fill(0.)
        arm = Arm(self.plant.model, self.setup.tool) if self.plant.payload is not None else None

        def device_sample(stamp):
            if stamp != self.host["ticks"][world, 0] * self.plant.dt:
                raise ValueError("Stale batch sensor sample")
            return self.host["mounts"][world]

        self.records[world] = AssemblyObserver(
            self.plant.model, self.setup, self.seeds[world], arm=arm,
            device_sample=device_sample, send=partial(self.send, self.indices[world]))

    def overlay_visuals(self, world, qpos, qvel):
        for i, name in enumerate(self.plant.motors.names):
            if name in self.actuator.prop_qpos_adr:
                qpos[self.actuator.prop_qpos_adr[name]] = self.phase[world, i]
                qvel[self.actuator.prop_dof_adr[name]] = 0.

    def publish(self, ticks, due):
        import warp as wp

        for destination, source in self.copies:
            wp.copy(destination, source)
        wp.synchronize_stream(wp.get_stream(self.plant.device))
        if (np.any(self.host["errors"]) or not np.array_equal(self.host["ticks"][:, 0], ticks)
                or any(not np.isfinite(a).all() for a in self.host.values())):
            raise RuntimeError("Invalid device state at a sensor boundary")
        for world in due:
            observer = self.records[world]
            self.data.time = ticks[world] * self.plant.dt
            for name in ("qpos", "qvel", "qacc", "ctrl"):
                getattr(self.data, name)[:] = self.host[name][world]
            dt = self.plant.dt if ticks[world] == 1 else .01
            self.phase[world] += self.sign * self.host["rpm"][world] * (np.pi / 30.) * dt
            self.overlay_visuals(world, self.data.qpos, self.data.qvel)
            arm = observer.assembly.arm
            if arm is not None:
                arm.target[:] = self.host["targets"][world]
                arm.enabled, arm.pwm = bool(self.host["commands"][world, 4]), int(self.host["commands"][world, 5])
            observer.runtime.publish(self.data)

    def close(self):
        for observer in self.records:
            if observer is not None:
                observer.runtime.shutdown()
        self.records.clear()
