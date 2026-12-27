"""Shared Newton/MJWarp host-load adapter and validated scene import."""

from copy import copy
from pathlib import Path

import mujoco
import newton
from newton.solvers import SolverMuJoCo
import numpy as np
import warp as wp

from .rigid_math import _cross


def _rotation(mj, q):
    flat = np.empty(9)
    mj.mju_quat2Mat(flat, q)
    return flat.reshape(3, 3)


def _free_joints(mj, model):
    """Validated MuJoCo coordinates shared by CPU, CUDA and batch seeding."""
    return tuple((int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j]),
                  model.body_ipos[model.jnt_bodyid[j]].copy())
                 for j in np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_FREE))


def _write_free_joint(mj, rot, data, q, qd, qi, vi, com):
    # Newton stores xyzw and a world-space COM twist. MuJoCo stores wxyz,
    # world origin velocity and angular velocity in the local body frame.
    pos, vel = data.qpos, data.qvel
    mj.mju_quat2Mat(rot, pos[qi+3:qi+7])
    r = rot.reshape(3, 3)
    q[qi+3:qi+6] = pos[qi+4:qi+7]
    q[qi+6] = pos[qi+3]
    omega = r @ vel[vi+3:vi+6]
    qd[vi:vi+3] = vel[vi:vi+3] + _cross(omega, r @ com)
    qd[vi+3:vi+6] = omega


def _validate_import(mj, source, converted, *, composed=False, proxy=False):
    """Reject incompatible inertias, actuator mappings and collision geometry."""
    def match(label, a, b):
        if a.shape != b.shape or not np.allclose(a, b, rtol=2e-5, atol=2e-6):
            raise ValueError(f"Newton import changed {label}")

    # A profile can move the passive hydrostatic marker after XML loading.
    cob = mj.mj_name2id(source, mj.mjtObj.mjOBJ_SITE, "cob_site")
    sites = source.actuator_trntype == mj.mjtTrn.mjTRN_SITE
    if (0 <= cob < converted.nsite and source.site_bodyid[cob] == 1
            and cob not in source.actuator_trnid[sites, 0]
            and converted.site(cob).name.rsplit("/", 1)[-1].rsplit("_", 1)[0] == "cob_site"):
        converted.site_pos[cob] = source.site_pos[cob]
    # Offline diagnostics also replay an actuator-free rigid body and a
    # one-axis surge rig. Neither exception applies to simulator vehicles.
    slide = (proxy and source.njnt == 1 and source.jnt_type[0] == mj.mjtJoint.mjJNT_SLIDE)
    if (proxy and (source.nbody != 2 or source.njnt != 1 or source.neq or source.nmocap
                   or np.any(source.actuator_trntype != mj.mjtTrn.mjTRN_SITE))):
        raise ValueError("Expected a single rigid proxy with one free or slide joint")
    if (source.nbody < 2 or source.njnt < 1 or (not proxy and source.nu < 1)
            or source.body_parentid[1] != 0
            or source.jnt_bodyid[0] != 1
            or source.jnt_qposadr[0] != 0 or source.jnt_dofadr[0] != 0
            or (not slide and source.jnt_type[0] != mj.mjtJoint.mjJNT_FREE)
            or (not composed and np.count_nonzero(source.jnt_type == mj.mjtJoint.mjJNT_FREE) != 1)
            or (not composed and np.any(source.actuator_trntype != mj.mjtTrn.mjTRN_SITE))
            or converted.nq != source.nq or converted.nv != source.nv or converted.nu != source.nu
            or converted.njnt != source.njnt
            or converted.nbody != source.nbody or converted.nsite != source.nsite
            or converted.nsensor
            or (source.neq and not composed) or source.ntendon or source.na):
        raise ValueError("Expected a single free-root vehicle with direct site actuators")
    if composed:
        if np.any(source.jnt_type == mj.mjtJoint.mjJNT_BALL):
            raise ValueError("Composed Newton supports free, hinge and slide joints")
        if converted.neq < source.neq or np.any(converted.eq_active0[source.neq:]):
            raise ValueError("Newton import changed active constraints")
        for key in ("eq_type", "eq_obj1id", "eq_obj2id", "eq_data", "eq_active0", "eq_solref", "eq_solimp"):
            match(key, getattr(source, key), getattr(converted, key)[:source.neq])
    for key in ("body_mass", "body_parentid", "body_pos", "jnt_type",
                "jnt_bodyid", "jnt_qposadr", "jnt_dofadr", "jnt_pos", "jnt_axis",
                "dof_armature", "dof_damping", "actuator_gear", "actuator_ctrlrange",
                "actuator_ctrllimited", "actuator_trntype", "actuator_gaintype", "actuator_biastype",
                "actuator_dyntype", "actuator_gainprm", "actuator_biasprm", "actuator_forcerange",
                "actuator_forcelimited", "site_bodyid", "site_pos"):
        match(key, getattr(source, key), getattr(converted, key))
    dynamic = source.body_mass > 0 if composed else np.ones(source.nbody, dtype=bool)
    match("body_ipos", source.body_ipos[dynamic], converted.body_ipos[dynamic])
    for i in range(1, source.nbody):
        name = source.body(i).name
        if not name or not converted.body(i).name.endswith("_" + name):
            raise ValueError(f"Newton body order changed at {i}")
        match("body orientation", _rotation(mj, source.body_quat[i]), _rotation(mj, converted.body_quat[i]))
        def inertia(model):
            r = _rotation(mj, model.body_iquat[i])
            return (r * model.body_inertia[i]) @ r.T
        match("body inertia", inertia(source), inertia(converted))
    for i in range(source.njnt):
        name = source.joint(i).name
        if name and not converted.joint(i).name.endswith("_" + name):
            raise ValueError(f"Newton joint order changed at {i}")
    for i in range(source.nsite):
        # Newton qualifies names and appends a numeric suffix.
        name = converted.site(i).name.rsplit("/", 1)[-1].rsplit("_", 1)[0]
        if name != source.site(i).name:
            raise ValueError(f"Newton site order changed at {i}")
        match(name, _rotation(mj, source.site_quat[i]), _rotation(mj, converted.site_quat[i]))
    match("actuator sites", source.actuator_trnid[:, 0], converted.actuator_trnid[:, 0])
    match("actuator reference sites", source.actuator_trnid[:, 1], converted.actuator_trnid[:, 1])
    # Composed integration binds the original collision model, so converted
    # collision transforms and mesh approximations do not enter the step.
    if not composed:
        mask = (source.geom_contype != 0) | (source.geom_conaffinity != 0)
        for key in ("geom_contype", "geom_conaffinity", "geom_type", "geom_bodyid", "geom_pos"):
            match(key, getattr(source, key)[mask], getattr(converted, key))
        # Some importers fill unused primitive size slots with repeated values.
        for i, kind in enumerate(converted.geom_type):
            # MuJoCo planes collide infinitely. Their sizes are rendering extents
            # and grid spacing. Type, body, mask, position and rotation still match.
            if kind == mj.mjtGeom.mjGEOM_PLANE:
                continue
            columns = (1 if kind == mj.mjtGeom.mjGEOM_SPHERE else
                       2 if (kind == mj.mjtGeom.mjGEOM_CYLINDER or kind == mj.mjtGeom.mjGEOM_CAPSULE) else 3)
            match("collision dimensions", source.geom_size[mask][i, :columns], converted.geom_size[i, :columns])
        for a, b in zip(source.geom_quat[mask], converted.geom_quat, strict=True):
            match("collision orientation", _rotation(mj, a), _rotation(mj, b))
    match("gravity", source.opt.gravity, converted.opt.gravity)


def _builder(newton, model):
    """Keep Newton's default vertical axis, including zero-gravity diagnostics."""
    gravity = model.opt.gravity
    if np.array_equal(gravity, [0., 0., -9.81]):
        return newton.ModelBuilder()
    return newton.ModelBuilder(gravity=tuple(map(float, gravity)))


def _bind_root_inertia(mj, builder, model):
    """Transfer component calibration applied after XML compilation into Newton."""
    # The source model owns the actual mass matrix. Coordinate conversion
    # must use that same root COM when mapping a twist to the joint origin.
    if not builder.body_label or not builder.body_label[0].endswith("/" + model.body(1).name):
        raise ValueError("Expected the same root before applying mass calibration")
    rotation = _rotation(mj, model.body_iquat[1])
    tensor = (rotation * model.body_inertia[1]) @ rotation.T
    builder.body_mass[0] = float(model.body_mass[1])
    builder.body_com[0] = wp.vec3(*model.body_ipos[1])
    builder.body_inertia[0] = wp.mat33(*tensor.ravel())


def _cuda_device(requested="cuda:0"):
    try:
        device = wp.get_device(requested)
    except (RuntimeError, ValueError, IndexError) as exc:
        raise RuntimeError("CUDA unavailable. Check the NVIDIA driver and visible devices or select --device cpu") from exc
    if not device.is_cuda:
        raise RuntimeError("CUDA requested but Warp selected a non-CUDA device")
    return device


def _warp_device(requested):
    if requested == "cpu":
        return wp.get_device("cpu")
    if requested == "cuda":
        return _cuda_device()
    raise ValueError("Choose device cpu or cuda")


def _plane_sparse(model):
    # MJWarp 4.1's auto-dense Jacobian can produce a nonfinite constraint
    # acceleration on simultaneous box/cylinder impacts on a plane. Choose the
    # sparse representation before stepping, preserving the contact law.
    return (model.opt.jacobian == mujoco.mjtJacobian.mjJAC_AUTO
            and np.any(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE))


def _bind_assembly(solver, model, worlds, device):
    """Keep Newton's checked coordinate maps and the exact source collisions."""
    import mujoco_warp as mjw

    if model.nmocap or np.any(solver.mj_model.eq_active0[model.neq:]):
        raise ValueError("Composed Newton requires inactive generated welds and no mocap")
    solver._kinematic_weld_eq = None
    solver.mj_model = model
    if _plane_sparse(model) or model.nsensor:
        model = copy(model)
        if _plane_sparse(model):
            model.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
        # Raw diagnostic scenes may still include XML sensors. The runner
        # supplies mounted samples from the state independently.
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SENSOR
    with wp.ScopedDevice(device):
        brakes = {key: worlds for key in ("jnt_stiffness", "qpos_spring", "dof_damping")}
        solver.mjw_model = mjw.put_model(model, batch_sizes=brakes)
        # On a fixed box floor MJWarp 4.1's generic convex manifold can
        # follow the tilted incident box instead of the supporting face.
        # Select its analytic box-box narrow phase on the device only.
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        boxes = collidable & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
        fixed = model.body_weldid[model.geom_bodyid] == 0
        if np.any(boxes & fixed):
            opt = solver.mjw_model.opt
            if np.any(boxes & ~fixed):
                opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
            # Cylinder-box still uses GJK/EPA. A micron of depth error
            # permits a much larger tangential offset on a curved surface,
            # producing spurious roll under symmetric impact.
            cylinders = collidable & (model.geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER)
            if np.any(cylinders & ~fixed):
                opt.ccd_tolerance.fill_(min(model.opt.ccd_tolerance, 1.e-8))
        solver.mjw_data = mjw.make_data(model, nworld=worlds, nconmax=256, njmax=512)
    if not solver.mjw_model.opt.run_collision_detection:
        raise RuntimeError("Assembly requires MJWarp collision detection")


class NewtonMuJoCoStep:
    """Run a single MJWarp world with host-evaluated controls and Cartesian loads.

    This adapter uses neither WarpT200 nor a resident hull. Its input state,
    including externally imposed poses and arm brakes, is refreshed every tick.
    """

    newton_mujoco = True
    resident_loads = False
    _tick_time = None

    def __init__(self, mj, model, scene, *, composed=False, proxy=False, device="cpu", graph=False):
        if not mj.__version__.startswith("4.1."):
            raise RuntimeError("Run make setup to install MuJoCo 4.1 for newton-mujoco")
        self.mj, self.model, self.graph = mj, model, graph
        self.device = device = _warp_device(device)
        self.capture_enabled = device.is_cpu or graph
        self.dt = float(model.opt.timestep)
        template = _builder(newton, model)
        SolverMuJoCo.register_custom_attributes(template)
        template.add_mjcf(str(Path(scene).resolve()), ctrl_direct=True)
        if not proxy:
            _bind_root_inertia(mj, template, model)
        builder = _builder(newton, model)
        SolverMuJoCo.register_custom_attributes(builder)
        builder.replicate(template, copy_count=1, separate_worlds=True)
        rigid = self.rigid = builder.finalize(device=device)
        self.solver = SolverMuJoCo(rigid, use_mujoco_cpu=False, use_mujoco_contacts=True,
                                  integrator="implicit", density=0., viscosity=0.)
        self.fluid = bool(model.opt.density or model.opt.viscosity)
        self.composed = bool(composed or proxy or self.fluid)
        self.imported_model = self.solver.mj_model
        _validate_import(mj, model, self.imported_model, composed=self.composed, proxy=proxy)
        # Fluid coefficients and wind may change every tick. Evaluate only
        # the passive fluid term on the query model and disable it in MJWarp.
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
            raise RuntimeError("Expected a matching Newton MJWarp world for host loads")
        self.rk4 = bool(self.solver.mjw_model.opt.integrator == mj.mjtIntegrator.mjINT_RK4)
        self.src, self.dst, self.control = rigid.state(), rigid.state(), rigid.control()
        self.free_joints = _free_joints(mj, model)
        # Keep CPU views on the same buffers as the captured graph. CUDA
        # transfers use Warp assignment and read back only after the stream joins.
        self._inputs = [self.src.joint_q, self.src.joint_qd, self.src.body_f]
        if model.nu:
            self._inputs.append(self.control.mujoco.ctrl)
        self._brakes = ("qpos_spring", "jnt_stiffness", "dof_damping")
        self._inputs.extend(getattr(self.solver.mjw_model, key) for key in self._brakes)
        if model.neq:
            self._inputs.append(d.eq_active)
        self._outputs = (d.nacon, d.overflow, d.qpos, d.qvel, d.qacc)
        if device.is_cpu:
            self._inputs = tuple(array.numpy() for array in self._inputs)
            self._outputs = tuple(array.numpy() for array in self._outputs)
        self.rot = np.empty(9)
        self.contact_count = 0
        self.steps = 0
        self.capture = None
        self.last_time = None
        backend = "CUDA" if device.is_cuda else "CPU"
        print(f"[physics] Newton SolverMuJoCo {backend} ready device={device} graph={int(self.capture_enabled)} "
              f"loads=host passive_fluid={int(self.fluid)} backend=MJWarp", flush=True)

    def __getattr__(self, name):
        return getattr(self.mj, name)

    def contact_samples(self):
        """Yield contacts from the latest MJWarp solve before the next step.

        Each sample contains two geom IDs, the contact point, the contact
        normal and the normal force in newtons. With no contacts, the
        iterator is empty.
        """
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
        """Advance the bound model by one fixed timestep and update data in place.

        MJWarp uses the host state, controls and Cartesian loads. Supply body
        loads through xfrc_applied and leave qfrc_applied zero. The adapter
        refreshes host position and velocity queries at the new simulation time.
        """
        if model is not self.model or model.opt.timestep != self.dt or np.any(data.qfrc_applied):
            raise ValueError("Expected unchanged scene, timestep and Cartesian loads")
        q, v = data.qpos.copy(), data.qvel.copy()
        for qi, vi, com in self.free_joints:
            _write_free_joint(self.mj, self.rot, data, q, v, qi, vi, com)
        loads = self._loads(model, data)
        if not all(np.isfinite(x).all() for x in (q, v, data.ctrl, loads, data.time)):
            raise ValueError("Nonfinite MJWarp state, commands or forces")
        inputs = [q, v, loads]
        if model.nu:
            inputs.append(data.ctrl)
        inputs.extend(getattr(model, key)[None, :] for key in self._brakes)
        if model.neq:
            inputs.append(data.eq_active[None, :])
        if self.device.is_cpu:
            for dest, source in zip(self._inputs, inputs, strict=True):
                dest[...] = source
        else:
            for dest, source in zip(self._inputs, inputs, strict=True):
                dest.assign(source.astype(np.float32) if source.dtype == np.float64 else source)
        d = self.data
        if self.last_time != data.time:
            d.qacc_warmstart.zero_()
        d.time.fill_(float(data.time))
        if self.capture_enabled and self.steps >= 2:
            if self.capture is None:
                with wp.ScopedCapture(device=self.device) as capture:
                    self._integrate()
                self.capture = capture.graph
            wp.capture_launch(self.capture)
        else:
            self._integrate()
        # Read the solved world before refreshing the query model. Never
        # integrate a second time on the host or replay a failed launch.
        if self.device.is_cuda:
            wp.synchronize_stream(wp.get_stream(self.device))
        outputs = self._outputs if self.device.is_cpu else (array.numpy() for array in self._outputs)
        contacts, overflow, qpos, qvel, qacc = outputs
        self.contact_count = int(contacts[0])
        if overflow.any() or not 0 <= self.contact_count <= d.naconmax:
            raise RuntimeError(f"Invalid MJWarp solver status {int(overflow[0])}, contacts {self.contact_count}")
        position, velocity, acceleration = qpos[0], qvel[0], qacc[0]
        if not all(np.isfinite(x).all() for x in (position, velocity, acceleration)):
            raise RuntimeError("Nonfinite MJWarp output")
        # MJWarp's Euler and implicit integrators move a translation by dt times
        # the new velocity, in float32. Repeat that sum from the float64 host
        # position to keep slow motion, for free bodies and the one-slide rig.
        # RK4 moves by a weighted stage velocity, so it adds MJWarp's float32
        # position difference to the host position. All other coordinates keep
        # MJWarp's float32 values.
        data.qpos[:] = position
        translations = [(qi, vi, 3) for qi, vi, _ in self.free_joints] or [(0, 0, 1)]
        for qi, vi, n in translations:
            step = (position[qi:qi+n] - q[qi:qi+n].astype(np.float32) if self.rk4
                    else self.dt * velocity[vi:vi+n])
            data.qpos[qi:qi+n] = q[qi:qi+n] + step
        data.qvel[:] = velocity
        data.qacc[:] = acceleration
        data.time += self.dt
        if self._tick_time is not None:
            data.time = self._tick_time(data.time)
        self.last_time = data.time
        self.steps += 1
        self.mj.mj_fwdPosition(model, data)
        self.mj.mj_fwdVelocity(model, data)
