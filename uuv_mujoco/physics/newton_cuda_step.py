"""Resident Newton/MJWarp plant and a synchronized single-vehicle sensor mirror."""

from copy import copy
from pathlib import Path
import time

import mujoco as mj
import newton
from newton.solvers import SolverMuJoCo
import numpy as np
import warp as wp

from .newton_mujoco_step import _bind_root_inertia, _builder, _free_joints, _validate_import, _write_free_joint
from .warp_t200 import WarpT200
from .warp_vehicle_hull import resident_hull


def _cuda_device(requested="cuda:0"):
    try:
        device = wp.get_device(requested)
    except (RuntimeError, ValueError, IndexError) as exc:
        raise RuntimeError("CUDA unavailable. Check the NVIDIA driver and visible devices or select --device cpu") from exc
    if not device.is_cuda:
        raise RuntimeError("CUDA requested but Warp selected a non-CUDA device")
    return device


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
    """Views into one pinned readback. The stock scene only mirrors the free root."""

    def __init__(self, model, motors, composed, mounts, device):
        self.nq, self.nv = (model.nq, model.nv) if composed else (7, 6)
        self.load_count = 6 * (model.nbody - 1) if composed and model.nu > motors else 6
        self.threads = max(self.nq, self.nv, model.nu, self.load_count)
        widths = (self.nq, self.nv, self.nv, self.load_count, model.nu, motors, motors, 8)
        self.mount_offset = sum(widths)
        width = self.mount_offset + 12 * int(mounts)
        self.output = wp.empty(width, dtype=float, device=device)
        self.staging = wp.empty(width, dtype=float, device="cpu", pinned=True)
        self.view = self.staging.numpy()
        (self.q, self.v, self.a, self.loads, self.ctrl, self.rpm,
         self.drive, self.status, self.sensors) = np.split(self.view, np.cumsum(widths))


def _bind_assembly(solver, model, worlds, device):
    """Keep Newton's checked coordinate maps and the exact source collisions."""
    import mujoco_warp as mjw

    if model.nmocap or np.any(solver.mj_model.eq_active0[model.neq:]):
        raise ValueError("Composed Newton requires inactive generated welds and no mocap")
    solver._kinematic_weld_eq = None
    solver.mj_model = model
    with wp.ScopedDevice(device):
        brakes = {key: worlds for key in ("jnt_stiffness", "qpos_spring", "dof_damping")}
        solver.mjw_model = mjw.put_model(model, batch_sizes=brakes)
        solver.mjw_data = mjw.make_data(model, nworld=worlds, nconmax=256, njmax=512)
    if not solver.mjw_model.opt.run_collision_detection:
        raise RuntimeError("Assembly requires MJWarp collision detection")


class NewtonCudaPlant:
    """One Newton state pair for independent worlds. No host integration."""

    def __init__(self, model, scene, physics, worlds=1, *, mirror=False, mounts=False, composed=False):
        self.device = device = _cuda_device()
        if type(worlds) is not int or worlds < 1 or (mirror and worlds != 1):
            raise ValueError("The interactive mirror requires exactly one world")
        if model.nbody < 2 or model.body(1).name != "base_link":
            raise ValueError("CUDA requires a named base_link free root")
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
    """Bridge a causal one-step CUDA plant to existing host sensor schedules."""

    newton_mujoco = True
    resident_cuda = True

    _tick_time = None

    def __init__(self, module, model, data, scene, physics, *, graph, source=None, composed=False, mounts=False):
        started = time.perf_counter()
        self.mj, self.model, self.graph = module, model, graph
        self.plant = p = NewtonCudaPlant(model, scene, physics, mirror=True, mounts=mounts or source is not None,
                                                    composed=composed)
        self.sample_time = None
        self._during_integration = None
        if source is not None:
            source.device_sample = self._sensor_sample
        self.actuator = physics.thruster_actuator_runtime
        self.wrench = physics.underwater_wrench_runtime
        self.names = p.motors.names
        n = p.motors.nu
        self.inputs = wp.empty(n+2, dtype=float, device="cpu", pinned=True)
        self.host = self.inputs.numpy()
        # Capture stable device views for a single atomic command upload.
        self.device_inputs = wp.empty(n+2, dtype=float, device=p.device)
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
        print(f"[physics] CUDA ready device={p.device} graph={int(graph)}", flush=True)
        print(f"[physics] name={p.device.name} "
              f"solver=Newton/MJWarp worlds=1 sensor_mounts={int(p.mounts is not None)} setup_s={time.perf_counter()-started:.3f}", flush=True)

    def __getattr__(self, name):
        return getattr(self.mj, name)

    def _sensor_sample(self, stamp):
        if stamp != self.sample_time:
            return None
        return self.plant.frame.sensors

    def contact_samples(self):
        """Return the last solved contacts, never a second host-side solve."""
        p = self.plant
        if p.steps and p.frame.status[3]:
            from .warp_payload import contact_samples
            yield from contact_samples(p, int(p.frame.status[3]))

    def prepare(self, data, due, dt):
        """Upload new commands only on the actual motor schedule."""
        p = self.plant
        held = bool(self.wrench.initial_depth_hold.get("active", False))
        if held or self.was_held:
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
        wp.copy(self.device_inputs, self.inputs)
        self.upload_bytes += self.host.nbytes

    def pause_inertia_history(self):
        """Reseed the optional acceleration history after any paused tick."""
        if self.plant.hull.added_mass_active:
            self._inertia_paused = True

    def _prepare_with_inertia(self, data, due, dt):
        """Match CPU sample-time and hold-release history for the next step."""
        p = self.plant
        now = float(data.time)
        if not np.isfinite(now):
            raise ValueError("Added-mass history requires finite simulation time")
        previous = self._inertia_previous_time
        held = bool(self.wrench.initial_depth_hold.get("active", False))
        release = self.was_held and not held
        elapsed = now - previous if previous is not None else 0.0
        if previous is not None and (not np.isfinite(elapsed) or not np.isclose(elapsed, p.dt, rtol=1e-7, atol=1e-9)):
            raise ValueError("CUDA added-mass path cannot resynchronize an external clock discontinuity")
        continuous = previous is not None and not self._inertia_paused and not release
        p.hull.set_history_interval(elapsed if continuous else 0.0)
        self._inertia_previous_time = now
        self._inertia_paused = False
        return type(self).prepare(self, data, due, dt)

    def mj_step(self, model, data):
        """Mirror the free state, site commands and instrumentation after one GPU integration."""
        if model is not self.model or model.opt.timestep != self.plant.dt or np.any(data.qfrc_applied):
            raise ValueError("Expected unchanged scene, timestep and Cartesian loading")
        p = self.plant
        p.advance(self.graph)
        try:
            # Only independent work from the previous, validated step belongs
            # here. The pinned mirror is unavailable until this stream joins.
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
        # Only the host query scene is refreshed. No CPU force evaluation or step.
        self.mj.mj_fwdPosition(model, data)
        self.mj.mj_fwdVelocity(model, data)
        if journal is not None:
            journal.mirror = time.perf_counter() - started
        if p.steps == 4 or p.steps % 20000 == 0:
            print(f"[physics] CUDA tick={p.steps} graphs={len(p.graphs)} command_bytes={self.upload_bytes} "
                  f"mirror_bytes={p.steps*p.view.nbytes} stream_wait_s={self.sync_s:.6f}", flush=True)


class NewtonCudaHostStep:
    """Run a single CUDA world with host-evaluated controls and Cartesian loads.

    This adapter uses neither WarpT200 nor a resident hull. Its input state,
    including externally imposed poses and arm brakes, is refreshed every tick.
    """

    newton_mujoco = True
    resident_cuda = False
    host_cuda = True
    _tick_time = None

    def __init__(self, module, model, scene, *, graph):
        self.mj, self.model, self.graph = module, model, graph
        self.device = device = _cuda_device()
        self.dt = float(model.opt.timestep)
        template = _builder(newton, model)
        SolverMuJoCo.register_custom_attributes(template)
        template.add_mjcf(str(Path(scene).resolve()), ctrl_direct=True)
        _bind_root_inertia(module, template, model)
        builder = _builder(newton, model)
        SolverMuJoCo.register_custom_attributes(builder)
        builder.replicate(template, copy_count=1, separate_worlds=True)
        rigid = self.rigid = builder.finalize(device=device)
        self.solver = SolverMuJoCo(rigid, use_mujoco_cpu=False, use_mujoco_contacts=True,
                                  integrator="implicit", density=0., viscosity=0.)
        _validate_import(module, model, self.solver.mj_model, composed=True)
        # Fluid coefficients and wind may change every tick. Evaluate only
        # the passive fluid term on the query model and disable it in MJWarp.
        self.fluid = bool(model.opt.density or model.opt.viscosity)
        source = model
        if self.fluid:
            source = copy(model)
            source.opt.density = source.opt.viscosity = 0.
            self.jac = np.empty((model.nbody - 1, 6, model.nv))
        _bind_assembly(self.solver, source, 1, device)
        self.data = d = self.solver.mjw_data
        if (self.solver.use_mujoco_cpu or d.nworld != 1 or rigid.body_count != model.nbody - 1
                or any(a.device != device or a.shape != (1, width) for a, width in (
                    (d.qpos, model.nq), (d.qvel, model.nv), (d.qacc, model.nv), (d.ctrl, model.nu)))):
            raise RuntimeError("Expected a matching Newton CUDA world for host loads")
        self.src, self.dst, self.control = rigid.state(), rigid.state(), rigid.control()
        self.free_joints = _free_joints(module, model)
        self.rot = np.empty(9)
        self.contact_count = 0
        self.steps = 0
        self.capture = None
        self.last_time = None
        print(f"[physics] Newton SolverMuJoCo CUDA ready device={device} graph={int(graph)} "
              f"loads=host passive_fluid={int(self.fluid)}", flush=True)

    def __getattr__(self, name):
        return getattr(self.mj, name)

    def contact_samples(self):
        if self.contact_count:
            from .warp_payload import contact_samples
            yield from contact_samples(self, self.contact_count)

    def _loads(self, model, data):
        loads = data.xfrc_applied[1:]
        if not self.fluid:
            return loads
        # A non-integrating passive evaluation preserves geom-specific drag
        # and lift, excluding damping, springs and gravity compensation.
        self.mj.mj_passive(model, data)
        for body, jac in enumerate(self.jac, 1):
            self.mj.mj_jacBodyCom(model, data, jac[:3], jac[3:], body)
        mapping = self.jac.reshape(-1, model.nv).T
        forces, _, rank, _ = np.linalg.lstsq(mapping, data.qfrc_fluid, rcond=None)
        if rank != model.nv or not np.allclose(mapping @ forces, data.qfrc_fluid):
            raise ValueError("Unable to represent the requested fluid loads at body COMs")
        return loads + forces.reshape(-1, 6)

    def _integrate(self):
        newton.eval_fk(self.rigid, self.src.joint_q, self.src.joint_qd, self.src)
        self.solver.step(self.src, self.dst, self.control, None, self.dt)

    def mj_step(self, model, data):
        if model is not self.model or model.opt.timestep != self.dt or np.any(data.qfrc_applied):
            raise ValueError("Expected unchanged scene, timestep and Cartesian loading")
        q, v = data.qpos.copy(), data.qvel.copy()
        for qi, vi, com in self.free_joints:
            _write_free_joint(self.mj, self.rot, data, q, v, qi, vi, com)
        loads = self._loads(model, data)
        if not all(np.isfinite(x).all() for x in (q, v, data.ctrl, loads, data.time)):
            raise ValueError("Nonfinite CUDA state, commands or forces")
        self.src.joint_q.assign(q.astype(np.float32))
        self.src.joint_qd.assign(v.astype(np.float32))
        self.src.body_f.assign(loads.astype(np.float32))
        self.control.mujoco.ctrl.assign(data.ctrl.astype(np.float32))
        for name in ("qpos_spring", "jnt_stiffness", "dof_damping"):
            getattr(self.solver.mjw_model, name).assign(getattr(model, name).astype(np.float32)[None, :])
        d = self.data
        if model.neq:
            d.eq_active.assign(data.eq_active[None, :])
        if self.last_time != data.time:
            d.qacc_warmstart.zero_()
        d.time.fill_(float(data.time))
        if self.graph and self.steps >= 2:
            if self.capture is None:
                with wp.ScopedCapture(device=self.device) as capture:
                    self._integrate()
                self.capture = capture.graph
            wp.capture_launch(self.capture)
        else:
            self._integrate()
        # Read the solved world before refreshing the query model. Never
        # integrate a second time on the host or replay a failed launch.
        wp.synchronize_stream(wp.get_stream(self.device))
        self.contact_count = int(d.nacon.numpy()[0])
        if d.overflow.numpy().any() or not 0 <= self.contact_count <= d.naconmax:
            raise RuntimeError("MJWarp contact or constraint overflow")
        position, velocity, acceleration = (array.numpy()[0] for array in (d.qpos, d.qvel, d.qacc))
        if not all(np.isfinite(x).all() for x in (position, velocity, acceleration)):
            raise RuntimeError("Nonfinite MJWarp output")
        data.qpos[:3] += position[:3] - q[:3].astype(np.float32)
        data.qpos[3:] = position[3:]
        data.qvel[:] = velocity
        data.qacc[:] = acceleration
        data.time += self.dt
        if self._tick_time is not None:
            data.time = self._tick_time(data.time)
        self.last_time = data.time
        self.steps += 1
        self.mj.mj_fwdPosition(model, data)
        self.mj.mj_fwdVelocity(model, data)
