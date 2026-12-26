"""Build a single checked Standard template and independent Newton worlds."""

from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import mujoco_warp as mjw
import newton
from newton.solvers import SolverMuJoCo
import numpy as np
import warp as wp

from uuv_mujoco.physics.newton_mujoco_step import _builder, _bind_root_inertia, _validate_import
from uuv_mujoco.physics.warp_arm import WarpArm
from uuv_mujoco.subsea.standard_valve import ValveEnv, VALVE, _TIP, _DEPTH, _DT
from uuv_mujoco.subsea.vehicle import vec


def memory(device):
    """Free bytes including Linux reclaimable pages on the host."""
    available = next(line for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    return dict(host_available=int(available.split()[1]) * 1024,
                gpu_free=device.free_memory, gpu_total=device.total_memory)


def check_capacity(device, worlds):
    """Conservative setup budget, including temporary solver and graph storage."""
    m = memory(device)
    if (worlds > 4096 or m["host_available"] < (20 << 30) + worlds * (3 << 20)
            or m["gpu_free"] < 0.30 * m["gpu_total"] + (1 << 30) + worlds * (2304 << 10)):
        raise MemoryError(f"Insufficient headroom for {worlds} worlds: {m}")


def spawn(seed):
    """Match ValveEnv.reset and the nine significant digits of vehicle.vec."""
    rng = np.random.default_rng(seed)
    axial = -rng.uniform(.12, .18)
    xyz = np.array(VALVE) - _TIP + [axial, rng.uniform(-.018, .018),
                                    -_DEPTH + rng.uniform(-.015, .015)]
    return axial, np.fromstring(vec(*xyz), sep=" ")


def _centered(xml, source):
    """Translate all world children once, preserving every parent-local transform."""
    root = ET.fromstring(xml)
    for node in root.find("worldbody"):
        key = "fromto" if "fromto" in node.attrib else "pos"
        points = np.fromstring(node.attrib[key], sep=" ").reshape(-1, 3)
        node.set(key, " ".join(map(str, (points-VALVE).ravel())))
    local = ET.tostring(root, encoding="unicode")
    m = mj.MjModel.from_xml_string(local)
    # Runner-prepared native fluid and the calibrated marker are post-XML.
    m.opt.density, m.opt.viscosity = source.opt.density, source.opt.viscosity
    m.site("cob_site").pos[:] = source.site("cob_site").pos
    for key in ("body_mass", "body_ipos", "body_inertia", "geom_size", "geom_friction",
                "geom_contype", "geom_conaffinity", "geom_quat", "eq_data", "eq_active0",
                "jnt_range", "dof_frictionloss", "dof_damping", "actuator_gear"):
        if not np.allclose(getattr(source, key), getattr(m, key), atol=1.e-12, rtol=0.):
            raise ValueError(f"Frame translation changed {key}")
    for prefix in ("body", "site", "geom", "cam", "light"):
        xyz = getattr(source, prefix + "_pos").copy()
        parents = source.body_parentid if prefix == "body" else getattr(source, prefix + "_bodyid")
        mask = parents == 0
        if prefix == "body":
            mask[0] = False
        xyz[mask] -= VALVE
        if not np.allclose(xyz, getattr(m, prefix + "_pos"), atol=1.e-12, rtol=0.):
            raise ValueError(f"Unexpected translation of {prefix}")
    return local, m


def _template(fixture):
    # Use the exact runtime-prepared source, including its post-compile edits.
    env = ValveEnv(fixture=fixture)
    try:
        env.reset(701)
        p = env.plant
        m, f = p.model, p.runtime.direct_forces
        if (m.opt.density or m.opt.viscosity or not np.array_equal(m.opt.gravity, (0, 0, -9.81))
                or m.opt.timestep != _DT or m.neq != 2 + int(fixture == "locked")
                or not np.all(p.data.eq_active) or not np.all(m.eq_active0)
                or m.nq != 17 or m.nv != 16 or m.nu != 8 or np.any(p.data.qvel)
                or np.any(p.data.ctrl) or np.any(f.current) or not p.config.live_instruments
                or p.scene.hull.max_force != 35 or list(p.axes) != [0, 1, 2, 3, 5]
                or list(p.indices) != list(range(6)) or not np.array_equal(spawn(701)[1], p.position)):
            raise ValueError("Unexpected Standard direct-force template")
        keys = [f"prop_{name}_j" for name in p.channels]
        keys.extend(["newton_stroke", "jaw_left_joint", "jaw_right_joint", "valve"])
        if [m.joint(i).name for i in range(m.njnt)] != ["world_joint", *keys]:
            raise ValueError("Unexpected joint order")
        valve = m.joint("valve")
        if (not np.allclose(valve.range, [0, np.pi/2]) or not valve.limited[0]
                or not np.array_equal(valve.axis, [1, 0, 0]) or m.dof_frictionloss[15] != .08
                or m.dof_damping[15] != .038 or valve.id in m.actuator_trnid[6:, 0]):
            raise ValueError("Expected passive Pipeline v2 shaft")
        xml, m = _centered(p.scene.xml, m)
        template = _builder(newton, m)
        SolverMuJoCo.register_custom_attributes(template)
        template.add_mjcf(xml, ctrl_direct=True)
        _bind_root_inertia(mj, template, m)
        constants = SimpleNamespace(linear=f._linear.copy(), quad=f._quad.copy(),
                                    offset=f.lift_offset.copy(), lift=9.81*f.displacement,
                                    inverse=f._inverse.copy(), lag=f._lag)
        return m, template, p.data.qpos.copy(), constants
    finally:
        env.close()


class Assembly:
    """Only the controller and direct-force load kernels are task-specific."""

    def __init__(self, worlds, device, fixture):
        check_capacity(device, worlds)
        self.worlds, self.device, self.dt = worlds, device, _DT
        self.model, template, self.initial, self.constants = _template(fixture)
        m = self.model
        builder = _builder(newton, m)
        SolverMuJoCo.register_custom_attributes(builder)
        builder.replicate(template, copy_count=worlds, spacing=(0., 0., 0.), separate_worlds=True)
        self.ids = np.array([i for i, label in enumerate(builder.body_label)
                             if label.endswith("/base_link")], dtype=np.int32)
        if not np.array_equal(self.ids, np.arange(worlds)*(m.nbody-1)):
            raise ValueError("Unexpected Newton world ordering")
        self.rigid = builder.finalize(device=device)
        del builder, template
        self.solver = SolverMuJoCo(self.rigid, use_mujoco_cpu=False, use_mujoco_contacts=True,
                                   integrator="implicit", density=0., viscosity=0.)
        _validate_import(mj, m, self.solver.mj_model, composed=True)
        from uuv_mujoco.assembly_runtime import _runner_imports
        with _runner_imports():
            from uuv_mujoco.physics.newton_cuda_step import _bind_assembly
        _bind_assembly(self.solver, m, worlds, device)
        self.data = d = self.solver.mjw_data
        if (self.solver.use_mujoco_cpu or d.nworld != worlds
                or self.rigid.body_count != worlds*(m.nbody-1)
                or any(a.device != device or a.shape != (worlds, width) for a, width in (
                    (d.qpos, m.nq), (d.qvel, m.nv), (d.ctrl, m.nu), (d.eq_active, m.neq)))):
            raise RuntimeError("Expected independent Newton/MJWarp CUDA worlds")
        self.states = self.rigid.state(), self.rigid.state()
        self.control = self.rigid.control()
        self.hull = SimpleNamespace(currents=wp.zeros(worlds, dtype=wp.vec3, device=device),
                                    surface=-VALVE[2])
        self.arm = WarpArm(self)
        if self.arm.kind != "gripper" or self.arm.bar is not None:
            raise RuntimeError("Expected one fixed gripper")

    def reset(self, seeds):
        q = np.tile(self.initial, (self.worlds, 1))
        axial = np.empty(self.worlds, np.float32)
        for i, seed in enumerate(seeds):
            axial[i], q[i, :3] = spawn(seed)
        q[:, :3] -= VALVE
        d = self.data
        mjw.reset_data(self.solver.mjw_model, d)
        d.qpos.assign(q.astype(np.float32))
        d.nacon.zero_()
        self.control.mujoco.ctrl.zero_()
        # Newton uses xyzw with zero initial COM velocity.
        q[:, 3:7] = q[:, [4, 5, 6, 3]]
        for state in self.states:
            state.joint_q.assign(q.astype(np.float32).ravel())
            state.joint_qd.zero_()
            state.clear_forces()
            newton.eval_fk(self.rigid, state.joint_q, state.joint_qd, state)
        arm = self.arm
        arm.reset_pending.fill_(1)
        arm.last_enabled.fill_(-1)
        arm.commands.assign(arm._commands)
        for array in (arm.initialized, arm.jaw_direction, arm.targets, arm.jaw_targets):
            array.zero_()
        return axial
