"""Resident Newton/MJWarp plant and a synchronized single-vehicle sensor mirror."""

from pathlib import Path
import time

import mujoco as mj
import newton
from newton.solvers import SolverMuJoCo
import numpy as np
import warp as wp

from .newton_mujoco_step import (
    NewtonMuJoCoStep, _bind_assembly, _cuda_device, _free_joints, _plane_sparse, _validate_import, _warp_device,
    _write_free_joint,
)
from .warp_t200 import WarpT200
from .warp_vehicle_hull import HOST_WRENCH_HOOKS, resident_hull


@wp.kernel
def _add_planar_force(loads: wp.array(dtype=wp.spatial_vector), force: wp.array(dtype=wp.vec3)):
    # The interactive mirror has one world and its root COM is body zero.
    loads[0] += wp.spatial_vector(force[0], wp.vec3())


@wp.kernel
def _finish_step(ticks: wp.array(dtype=int), motor_dt: wp.array(dtype=float),
                 time_s: wp.array(dtype=float), dt: float, overflow: wp.array(dtype=int),
                 errors: wp.array(dtype=int)):
    i = wp.tid()
    ticks[i] += 1
    # Keep the solver clock bounded by float32 representation error, without
    # adding 0.5 ms to a progressively less precise float on every step.
    time_s[i] = float(ticks[i]) * dt
    motor_dt[i] = -1.0
    errors[i] = errors[i] | overflow[i]


@wp.kernel
def _pack_mirror(
    q: wp.array2d(dtype=float), v: wp.array2d(dtype=float), a: wp.array2d(dtype=float),
    loads: wp.array(dtype=wp.spatial_vector), ctrl: wp.array(dtype=float),
    rpm: wp.array2d(dtype=float), drive: wp.array2d(dtype=float),
    fraction: wp.array(dtype=float), ticks: wp.array(dtype=int),
    errors: wp.array(dtype=int), contacts: wp.array(dtype=int), buoyancy: wp.array(dtype=wp.vec4),
    output: wp.array(dtype=float), nq: int, nv: int, load_count: int,
):
    i = wp.tid()
    v0 = nq
    a0 = v0 + nv
    f0 = a0 + nv
    c0 = f0 + load_count
    r0 = c0 + ctrl.shape[0]
    d0 = r0 + rpm.shape[1]
    status = d0 + rpm.shape[1]
    if i < nq:
        output[i] = q[0, i]
    if i < nv:
        output[v0+i] = v[0, i]
        output[a0+i] = a[0, i]
    if i < load_count:
        output[f0+i] = loads[i // 6][i % 6]
    if i < ctrl.shape[0]:
        output[c0+i] = ctrl[i]
    if i < rpm.shape[1]:
        output[r0+i] = rpm[0, i]
        output[d0+i] = drive[0, i]
    if i == 0:
        output[status] = fraction[0]
        output[status+1] = float(ticks[0])
        output[status+2] = float(errors[0])
        output[status+3] = float(contacts[0])
        b = buoyancy[0]
        output[status+4] = b[0]
        output[status+5] = b[1]
        output[status+6] = b[2]
        output[status+7] = b[3]


class Mirror:
    """Views of CPU output or pinned CUDA readback, including optional mounts."""

    def __init__(self, model, motors, composed, mounts, device):
        self.nq, self.nv = (model.nq, model.nv) if composed else (7, 6)
        self.load_count = 6 * (model.nbody - 1) if composed and model.nu > motors else 6
        self.threads = max(self.nq, self.nv, model.nu, self.load_count)
        widths = (self.nq, self.nv, self.nv, self.load_count, model.nu, motors, motors, 8)
        self.mount_offset = sum(widths)
        width = self.mount_offset + 12 * int(mounts)
        self.output = wp.empty(width, dtype=float, device=device)
        self.staging = wp.empty(width, dtype=float, device="cpu", pinned=True) if device.is_cuda else self.output
        self.view = self.staging.numpy()
        (self.q, self.v, self.a, self.loads, self.ctrl, self.rpm,
         self.drive, self.status, self.sensors) = np.split(self.view, np.cumsum(widths))


class NewtonCudaPlant:
    """One Newton state pair for independent worlds. No host integration."""

    def __init__(self, model, scene, physics, worlds=1, *, mirror=False, mounts=False, composed=False, device="cuda"):
        self.device = device = _warp_device(device)
        if type(worlds) is not int or worlds < 1 or (mirror and worlds != 1):
            raise ValueError("The interactive mirror requires exactly one world")
        if model.nbody < 2 or model.body(1).name != "base_link":
            raise ValueError("MJWarp requires a named base_link free root")
        self.model = model
        self.payload = None
        if model.opt.density or model.opt.viscosity:
            raise ValueError("Disable MuJoCo fluid forces before using the Warp hull")
        self.worlds, self.dt = worlds, float(model.opt.timestep)
        template = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(template)
        template.add_mjcf(str(Path(scene).resolve()), ctrl_direct=True)
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.replicate(template, copy_count=worlds, separate_worlds=True)
        ids = np.array([i for i, key in enumerate(builder.body_label) if key.endswith("/base_link")], np.int32)
        if len(ids) != worlds or ids[0] != 0:
            raise ValueError("Missing or reordered Newton hull bodies")
        self.ids = ids
        self.rigid = builder.finalize(device=device)
        # MJWarp can reserve several candidate points per box before filtering.
        # The detailed BlueROV2 frame reaches 50 on a level floor impact, above
        # the auto-sized 48 slots. Keep the overflow guard active on every tick.
        cad = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "cad_float_port_fore") >= 0
        self.solver = SolverMuJoCo(self.rigid, use_mujoco_cpu=False, use_mujoco_contacts=True,
                                   nconmax=128 if cad else None,
                                   jacobian="sparse" if _plane_sparse(model) else None,
                                   integrator="implicit", density=0., viscosity=0.)
        converted = self.solver.mj_model
        _validate_import(mj, model, converted, composed=composed)
        if composed:
            _bind_assembly(self.solver, model, worlds, device)
        self.data = d = self.solver.mjw_data
        if (self.solver.use_mujoco_cpu or d.nworld != worlds
                or any(a.device != device or a.shape != (worlds, width) for a, width in (
                    (d.qpos, model.nq), (d.qvel, model.nv), (d.qacc, model.nv), (d.ctrl, model.nu)))
                or self.rigid.body_count != worlds * (model.nbody - 1)
                or not np.array_equal(ids, np.arange(worlds) * (model.nbody - 1))):
            raise RuntimeError("Expected matching resident Newton and MJWarp worlds")
        self.states = (self.rigid.state(), self.rigid.state())
        self.current = 0
        self.control = self.rigid.control()
        self.motors = WarpT200(physics.thruster_actuator_runtime, ids, device)
        self.errors = wp.zeros(worlds, dtype=int, device=device)
        wrench = physics.underwater_wrench_runtime
        self.hull = resident_hull(wrench, ids, device, self.motors, self.errors)
        self.targets = wp.zeros((worlds, self.motors.nu), dtype=float, device=device)
        self.motor_dt = wp.full(worlds, value=-1., dtype=float, device=device)
        self.ticks = wp.zeros(worlds, dtype=int, device=device)
        self.planar_force = None
        self.graphs = {}
        self.steps = 0
        self.mirror = mirror
        self.mounts = None
        if mounts:
            from .warp_mounts import WarpMounts
            self.mounts = WarpMounts(model, device)
        if mirror:
            self.frame = Mirror(model, self.motors.nu, composed, mounts, device)
            self.view = self.frame.view
        elif mounts:
            self.mount_samples = wp.zeros(12 * worlds, dtype=float, device=device)
        if model.nu != self.motors.nu:
            from .warp_arm import WarpArm
            self.payload = WarpArm(self)
        self.free_joints = _free_joints(mj, model)
        newton.eval_fk(self.rigid, self.state.joint_q, self.state.joint_qd, self.state)

    @property
    def state(self):
        """Return the current Newton input for the next integration."""
        return self.states[self.current]

    def seed(self, data):
        """Initialize the single live plant or apply an explicit hold/release."""
        q, v = data.qpos.copy(), data.qvel.copy()
        if (q.shape != (self.model.nq,) or v.shape != (self.model.nv,)
                or not np.isfinite(q).all() or not np.isfinite(v).all()):
            raise ValueError("Expected a complete finite initial state and unit quaternion")
        rot = np.empty(9)
        for qi, vi, com in self.free_joints:
            if not np.isclose(np.linalg.norm(q[qi+3:qi+7]), 1., atol=1e-5):
                raise ValueError("Expected a unit quaternion for each free joint")
            _write_free_joint(mj, rot, data, q, v, qi, vi, com)
        self.state.joint_q.assign(np.tile(q, self.worlds).astype(np.float32))
        self.state.joint_qd.assign(np.tile(v, self.worlds).astype(np.float32))
        newton.eval_fk(self.rigid, self.state.joint_q, self.state.joint_qd, self.state)
        self.data.qacc_warmstart.zero_()

    def _enqueue(self, index):
        src, dst = self.states[index], self.states[1-index]
        src.clear_forces()
        if self.payload is not None:
            self.payload.launch(src)
        self.motors.launch(src, self.control, self.targets, self.motor_dt, self.hull.currents)
        if self.hull.added_mass_active and not self.mirror:
            self.hull.set_batch_interval(self.ticks, self.dt)
        self.hull.launch(src, self.motors.reaction_world)
        if self.planar_force is not None:
            wp.launch(_add_planar_force, 1, device=self.device, inputs=[src.body_f, self.planar_force])
        self.solver.step(src, dst, self.control, None, self.dt)
        d = self.data
        wp.launch(_finish_step, self.worlds, device=self.device,
                  inputs=[self.ticks, self.motor_dt, d.time, self.dt, d.overflow, self.errors])
        if self.mirror:
            f = self.frame
            wp.launch(_pack_mirror, f.threads, device=self.device,
                      inputs=[d.qpos, d.qvel, d.qacc, src.body_f, self.control.mujoco.ctrl, self.motors.rpm,
                              self.motors.drive, self.hull.fractions, self.ticks, self.errors, d.nacon,
                              self.hull.buoyancy, f.output, f.nq, f.nv, f.load_count])
            if self.mounts is not None:
                self.mounts.launch(d, f.output, f.mount_offset)
            if self.device.is_cuda:
                wp.copy(f.staging, f.output)
        elif self.mounts is not None:
            self.mounts.launch(d, self.mount_samples, 0)

    def advance(self, graph=True):
        """Issue exactly one integration. Capture never consumes a physical tick."""
        index = self.current
        if graph and self.steps >= 2:
            if index not in self.graphs:
                with wp.ScopedCapture(device=self.device) as capture:
                    self._enqueue(index)
                self.graphs[index] = capture.graph
            wp.capture_launch(self.graphs[index])
        else:
            self._enqueue(index)
        self.current = 1-index
        self.steps += 1


class NewtonCudaStep:
    """Bridge a causal one-step MJWarp plant to existing host sensor schedules."""

    newton_mujoco = True
    resident_loads = True
    release_seeded = False

    _tick_time = None
    actuator = None

    def __init__(self, module, model, data, scene, physics, *, graph, source=None, composed=False, mounts=False, device="cuda"):
        started = time.perf_counter()
        self.mj, self.model, self.graph = module, model, graph
        self.plant = p = NewtonCudaPlant(model, scene, physics, mirror=True, mounts=mounts or source is not None,
                                         composed=composed, device=device)
        self.capture_enabled = p.device.is_cpu or graph
        self.sample_time = None
        self._during_integration = None
        if source is not None:
            source.device_sample = self._sensor_sample
        self.actuator = physics.thruster_actuator_runtime
        self.wrench = physics.underwater_wrench_runtime
        self.names = p.motors.names
        n = p.motors.nu
        # Host copies for the thrust load readers; geometry is fixed, so mj_step
        # needs only the mirrored ctrl. Rows follow motors.names.
        self.thrust_ids = p.motors.actuator_ids.numpy().astype(np.intp)
        self.thrust_axes = p.motors.axes.numpy().astype(np.float64)
        self.thrust_moments = p.motors.moments.numpy().astype(np.float64)
        self._drop_thruster_diagnostics()
        self.inputs = wp.empty(n+2, dtype=float, device="cpu", pinned=p.device.is_cuda)
        self.host = self.inputs.numpy()
        # Capture stable device views for a single atomic command upload.
        self.device_inputs = wp.empty(n+2, dtype=float, device=p.device) if p.device.is_cuda else self.inputs
        p.targets = self.device_inputs[:n].reshape((1, n))
        p.motor_dt = self.device_inputs[n:n+1]
        previous_voltage = p.motors.voltage
        p.motors.voltage = self.device_inputs[n+1:n+2]
        p.targets.zero_()
        p.motor_dt.fill_(-1.)
        wp.copy(p.motors.voltage, previous_voltage)
        self.was_held = True
        self.motor_due = False
        self.upload_bytes = 0
        self.sync_s = 0.
        if p.hull.added_mass_active:
            self._inertia_previous_time = None
            self._inertia_paused = False
            self.prepare = self._prepare_with_inertia
        wp.synchronize_device(p.device)
        self.backend = "CUDA" if p.device.is_cuda else "MJWarp CPU"
        print(f"[physics] {self.backend} ready device={p.device} graph={int(self.capture_enabled)}", flush=True)
        print(f"[physics] Newton SolverMuJoCo {'CUDA' if p.device.is_cuda else 'CPU'} backend=MJWarp "
              f"loads=resident name={p.device.name} solver=Newton/MJWarp worlds=1 "
              f"sensor_mounts={int(p.mounts is not None)} setup_s={time.perf_counter()-started:.3f}", flush=True)

    def __getattr__(self, name):
        return getattr(self.mj, name)

    def _sensor_sample(self, stamp):
        if stamp != self.sample_time or self.plant.mounts is None:
            return None
        return self.plant.frame.sensors

    def contact_samples(self):
        """Return the last solved contacts, never a second host-side solve."""
        p = self.plant
        if p.steps and p.frame.status[3]:
            from .warp_payload import contact_samples
            yield from contact_samples(p, int(p.frame.status[3]))

    def _drop_thruster_diagnostics(self):
        """Leave per-thruster values missing: the Warp plant does not mirror them."""
        a = self.actuator
        a.last_static_force_n, a.last_immersion_scale, a.last_inflow_multiplier = {}, {}, {}

    def seed_release_motors(self):
        """Install the host release snapshot in the buffers used by both graphs."""
        from physics.t200 import _current_pwm
        from sim.physics.thruster_force_performance import native_pwm_direction

        a, motors = self.actuator, self.plant.motors
        perf = a.perf_cfg
        voltage = perf["selected_voltage"]
        drive = [a.state[name] for name in self.names]
        pwm = [_current_pwm(native_pwm_direction(name, perf) * a.state[name]) for name in self.names]
        amps = np.interp(pwm, perf["pwm"], perf["current_a"])
        # Preserve the sampled force (including immersion and inflow) until
        # the next motor deadline. A release consumes no filter interval.
        motors.rpm.assign(np.array([[a.rotor_rpm[name] for name in self.names]], np.float32))
        motors.drive.assign(np.array([drive], np.float32))
        motors.force.assign(np.array([[a.force_cmd[name] for name in self.names]], np.float32))
        motors.sample.assign(np.array([[
            (a.last_static_force_n[name], a.last_immersion_scale[name]) for name in self.names
        ]], np.float32))
        motors.amps.assign(amps[None].astype(np.float32))
        motors.power.assign((amps[None] * voltage).astype(np.float32))
        motors.voltage.fill_(voltage)
        motors.invalid.zero_()
        # The host seed has just filled these; they would stay frozen from here.
        # Its body force and torque match the installed thrust until the next deadline.
        self._drop_thruster_diagnostics()
        self.release_seeded = True

    def _reject_late_loads(self):
        """Raise for a host load hook attached after load selection."""
        late = [key for key in HOST_WRENCH_HOOKS if getattr(self.wrench, key, None) is not None]
        if getattr(self.actuator, "axial_disk", None) is not None:
            late.append("axial_disk")
        if late:
            raise ValueError("Resident loads cannot evaluate " + ", ".join(late) + "; attach before step setup")

    def prepare(self, data, due, dt):
        """Upload new commands only on the actual motor schedule."""
        self._reject_late_loads()
        p = self.plant
        held = bool(self.wrench.initial_depth_hold.get("active", False))
        # The host may impose a new free pose between ticks (replay, depth
        # hold or a moved fixture). Ignore display-only propeller hinges.
        reseed = held or self.was_held
        if not reseed:
            for qi, vi, _ in p.free_joints:
                if (not np.array_equal(data.qpos[qi:qi+7], p.frame.q[qi:qi+7])
                        or not np.array_equal(data.qvel[vi:vi+6], p.frame.v[vi:vi+6])):
                    reseed = True
                    if p.hull.added_mass_active:
                        p.hull.set_history_interval(0.)
                    break
        if reseed:
            p.seed(data)
        self.was_held = held
        self.motor_due = due
        if not due:
            return
        a = self.actuator
        from sim.physics.thruster_voltage import update_supply_voltage
        update_supply_voltage(a.perf_cfg, float(data.time))
        self.host[:-2] = [a.target[name] for name in self.names]
        self.host[-2:] = dt, a.perf_cfg["selected_voltage"]
        if not np.isfinite(self.host).all() or dt < 0:
            raise ValueError("Expected finite motor inputs and nonnegative interval")
        if p.device.is_cuda:
            wp.copy(self.device_inputs, self.inputs)
        self.upload_bytes += self.host.nbytes

    def pause_inertia_history(self):
        """Reseed the optional acceleration history after any paused tick."""
        if self.plant.hull.added_mass_active:
            self._inertia_paused = True

    def _prepare_with_inertia(self, data, due, dt):
        """Match CPU sample-time and hold-release history for the next step."""
        self._reject_late_loads()
        p = self.plant
        now = float(data.time)
        if not np.isfinite(now):
            raise ValueError("Added-mass history requires finite simulation time")
        previous = self._inertia_previous_time
        held = bool(self.wrench.initial_depth_hold.get("active", False))
        release = self.was_held and not held
        elapsed = now - previous if previous is not None else 0.0
        if previous is not None and (not np.isfinite(elapsed) or not np.isclose(elapsed, p.dt, rtol=1e-7, atol=1e-9)):
            raise ValueError("MJWarp added-mass path cannot resynchronize an external clock discontinuity")
        continuous = previous is not None and not self._inertia_paused and not release
        p.hull.set_history_interval(elapsed if continuous else 0.0)
        self._inertia_previous_time = now
        self._inertia_paused = False
        return type(self).prepare(self, data, due, dt)

    def _prepare_planar_force(self, memory):
        from sim.runtime.underwater_hydrodynamics_custom import _resident_planar_force

        p = self.plant
        if memory is None:
            p.graphs.clear()
            p.planar_force = None
            return
        force = _resident_planar_force(self.wrench, memory, p.hull, p.dt)
        if p.planar_force is None:
            p.graphs.clear()
            p.planar_force = wp.empty(1, dtype=wp.vec3, device=p.device)
        p.planar_force.assign(force[None].astype(np.float32))

    def mj_step(self, model, data):
        """Mirror the free state, site commands and instrumentation after one MJWarp integration."""
        if model is not self.model or model.opt.timestep != self.plant.dt or np.any(data.qfrc_applied):
            raise ValueError("Expected unchanged scene, timestep and Cartesian loading")
        p = self.plant
        # Replay clients can attach or detach water memory after graph capture.
        # Advance it outside capture so each physical tick consumes one sample.
        memory = getattr(self.wrench, "planar_fluid_memory", None)
        if memory is not None or p.planar_force is not None:
            self._prepare_planar_force(memory)
        p.advance(self.capture_enabled)
        if p.device.is_cuda:
            try:
                # Only independent work from the previous validated step may
                # overlap CUDA. The mirror is unavailable until the stream joins.
                if self._during_integration is not None:
                    self._during_integration()
            finally:
                started = time.perf_counter()
                wp.synchronize_stream(wp.get_stream(p.device))
                self.sync_s += time.perf_counter() - started
        journal = getattr(self, "job_trace", None)
        if journal is not None:
            started = time.perf_counter()
        f = p.frame
        fraction, tick, error, contacts = f.status[:4]
        buoy_point, buoy_force = f.status[4:7], float(f.status[7])
        if np.isfinite(error) and int(error) & 32:
            raise RuntimeError("R147 live requires valid submerged geometry and still water")
        if np.isfinite(error) and int(error) & 16:
            raise RuntimeError("R147 reproduction requires full immersion in still water")
        if not np.isfinite(f.view).all() or tick != p.steps or error or contacts > p.data.naconmax:
            raise RuntimeError(f"Invalid MJWarp output at tick {p.steps}, counter/overflow/contacts {f.status[1:]}")
        data.qpos[:f.nq] = f.q
        data.qvel[:f.nv] = f.v
        data.qacc[:f.nv] = f.a
        data.xfrc_applied[1:1+f.load_count//6] = f.loads.reshape(-1, 6)
        data.ctrl[:] = f.ctrl
        data.time += p.dt
        if self._tick_time is not None:
            data.time = self._tick_time(data.time)
        self.sample_time = data.time
        self.wrench.last_buoy_point[:] = buoy_point
        self.wrench.last_buoy_force[:] = (0., 0., buoy_force)
        if self.motor_due:
            for i, name in enumerate(self.names):
                self.actuator.rotor_rpm[name] = float(f.rpm[i])
                self.actuator.state[name] = float(f.drive[i])
                self.actuator.force_cmd[name] = float(f.ctrl[self.actuator.actuator_ids[name]])
            # The step loop changes thrust only on a motor deadline or a release seed. Like the
            # host path, these are body-frame site loads without reaction torque.
            thrust = f.ctrl[self.thrust_ids]
            self.actuator.last_force_body = thrust @ self.thrust_axes
            self.actuator.last_torque_body = thrust @ self.thrust_moments
        # Only the host query scene is refreshed. No CPU force evaluation or step.
        self.mj.mj_fwdPosition(model, data)
        self.mj.mj_fwdVelocity(model, data)
        if journal is not None:
            journal.mirror = time.perf_counter() - started
        if p.steps == 4 or p.steps % 20000 == 0:
            print(f"[physics] {self.backend} tick={p.steps} graphs={len(p.graphs)} command_bytes={self.upload_bytes} "
                  f"mirror_bytes={p.steps*p.view.nbytes} stream_wait_s={self.sync_s:.6f}", flush=True)


class NewtonCudaHostStep(NewtonMuJoCoStep):
    """Compatibility constructor for callers requesting a CUDA host-load world."""

    def __init__(self, module, model, scene, *, graph, device="cuda", proxy=False, composed=True):
        super().__init__(module, model, scene, device=device, graph=graph, proxy=proxy, composed=composed)
