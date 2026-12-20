"""Device-side payload loads for the existing assumed link model.

The caller owns model construction, state reset and graph capture. Each world
retains independent controller state and reads its own previous contact solve.
"""
import mujoco as mj
import numpy as np
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5

from uuv_mujoco.subsea.arm import Arm, joint_targets


@wp.kernel
def link_loads(
    body_ids: wp.array2d(dtype=int), pose: wp.array(dtype=wp.transform),
    twist: wp.array(dtype=wp.spatial_vector), loads: wp.array(dtype=wp.spatial_vector),
    centers: wp.array(dtype=wp.vec3), drag: wp.array(dtype=wp.vec3),
    buoyant_mass: wp.array(dtype=float), radius: wp.array(dtype=float),
    currents: wp.array(dtype=wp.vec3), gravity: wp.vec3, surface: float,
):
    world, link = wp.tid()
    body = body_ids[world, link]
    q = wp.transform_get_rotation(pose[body])
    center = wp.transform_get_translation(pose[body]) + wp.quat_rotate(q, centers[link])
    depth = wp.clamp((surface - center[2]) / radius[link], -1.0, 1.0)
    fraction = 0.5 + 0.75 * depth - 0.25 * depth * depth * depth
    velocity = wp.spatial_top(twist[body])
    omega = wp.spatial_bottom(twist[body])
    relative = wp.quat_rotate_inv(q, velocity - currents[world])
    resistance = wp.cw_mul(drag[link], wp.cw_mul(relative, wp.abs(relative)))
    force = -fraction * (wp.quat_rotate(q, resistance) + buoyant_mass[link] * gravity)
    torque = -0.02 * fraction * wp.cw_mul(omega, wp.abs(omega))
    loads[body] += wp.spatial_vector(force, torque)


@wp.kernel
def joint_controls(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float),
                   qadr: wp.array(dtype=int), vadr: wp.array(dtype=int),
                   motors: wp.array(dtype=int), targets: wp.array2d(dtype=float),
                   enabled: wp.array(dtype=int), nu: int, control: wp.array(dtype=float)):
    world, joint = wp.tid()
    value = 0.0
    if enabled[world] != 0:
        value = wp.clamp(30.0 * (targets[world, joint] - qpos[world, qadr[joint]])
                         - 4.0 * qvel[world, vadr[joint]], -8.0, 8.0)
    control[world * nu + motors[joint]] = value


@wp.kernel
def _controls(
    q: wp.array(dtype=float), qd: wp.array(dtype=float), nq: int, nv: int, nu: int,
    arm_q: wp.array(dtype=int), arm_v: wp.array(dtype=int), arm_j: wp.array(dtype=int),
    arm_m: wp.array(dtype=int), jaw_q: wp.array(dtype=int), jaw_v: wp.array(dtype=int),
    jaw_j: wp.array(dtype=int), jaw_m: wp.array(dtype=int), fingers: wp.array(dtype=int),
    targets: wp.array2d(dtype=float), commands: wp.array2d(dtype=float),
    reset: wp.array(dtype=int), last_enabled: wp.array(dtype=int),
    jaw_targets: wp.array2d(dtype=float), jaw_direction: wp.array(dtype=int),
    initialized: wp.array(dtype=int), dt: float,
    stiffness: wp.array2d(dtype=float), damping: wp.array2d(dtype=float),
    spring: wp.array2d(dtype=float), ctrl: wp.array(dtype=float),
    anchors: wp.array2d(dtype=wp.vec3), axes: wp.array2d(dtype=wp.vec3),
    cone: int, count: wp.array(dtype=int), contact_world: wp.array(dtype=int),
    geom: wp.array(dtype=wp.vec2i), position: wp.array(dtype=wp.vec3),
    frame: wp.array(dtype=wp.mat33), friction: wp.array(dtype=vec5),
    dim: wp.array(dtype=int), address: wp.array2d(dtype=int),
    adhesion: wp.array(dtype=float), efc_force: wp.array2d(dtype=float),
):
    w = wp.tid()
    active = int(commands[w, 4])
    resetting = reset[w] != 0
    if resetting:
        initialized[w] = 0
        last_enabled[w] = -1
        reset[w] = 0
    for j in range(arm_q.shape[0]):
        angle = q[w * nq + arm_q[j]]
        if last_enabled[w] != active:
            if active == 0:
                spring[w, arm_q[j]] = angle
                stiffness[w, arm_j[j]] = 90.0
                damping[w, arm_v[j]] = 2.0
            else:
                stiffness[w, arm_j[j]] = 0.0
                damping[w, arm_v[j]] = 0.2
        if commands[w, 6] != 0.0:
            targets[w, j] = commands[w, j]
        elif last_enabled[w] != active or active == 0:
            targets[w, j] = angle
        command = 0.0
        if active != 0:
            command = wp.clamp(30.0 * (targets[w, j] - angle) - 4.0 * qd[w * nv + arm_v[j]], -8.0, 8.0)
        ctrl[w * nu + arm_m[j]] = command
    last_enabled[w] = active
    direction = 0
    if active != 0:
        if commands[w, 5] > 1530.0:
            direction = 1
        elif commands[w, 5] < 1470.0:
            direction = -1
    for jaw in range(2):
        theta = q[w * nq + jaw_q[jaw]]
        stroke = (0.020 * wp.sin(theta) - 0.000130) / wp.cos(theta) + 0.000130
        aperture = (0.031 / 0.0135) * stroke
        target = jaw_targets[w, jaw]
        if initialized[w] == 0 or direction == 0 or direction != jaw_direction[w]:
            target = aperture
        else:
            target = wp.clamp(target + float(direction) * (0.031 / 1.6) * dt, -0.01325, 0.031)
        jaw_targets[w, jaw] = target
        limit = 48.5
        total = float(0.0)
        moment = float(0.0)
        if not resetting:
            for c in range(wp.min(count[0], geom.shape[0])):
                if contact_world[c] == w:
                    g = geom[c]
                    touches = False
                    if g[0] >= 0 and g[0] < fingers.shape[0] and fingers[g[0]] == jaw:
                        touches = True
                    if g[1] >= 0 and g[1] < fingers.shape[0] and fingers[g[1]] == jaw:
                        touches = True
                    if touches:
                        normal = wp.vec3(frame[c][0, 0], frame[c][0, 1], frame[c][0, 2])
                        lever = wp.abs(wp.dot(wp.cross(position[c] - anchors[w, jaw_j[jaw]], normal), axes[w, jaw_j[jaw]]))
                        f = contact_force_fn(cone, frame, friction, dim, address, adhesion, efc_force, count, w, c, False)[0]
                        total += f
                        moment += lever * f
        if total > 1.0e-6:
            limit = wp.min(48.5, 62.0 * wp.max(0.005, moment / total) / 0.067)
        force = 2000.0 * (target - aperture) - 8.0 * 0.067 * qd[w * nv + jaw_v[jaw]]
        if direction != 0 and target > 0.0 and target < 0.031:
            cosine = wp.cos(theta)
            omega = float(direction) * (0.0135 / 1.6) * cosine * cosine / (0.020 - 0.000130 * wp.sin(theta))
            force += (damping[w, jaw_v[jaw]] / 0.067 + 8.0 * 0.067) * omega
        command = float(0.0)
        if active != 0:
            command = wp.clamp(force, -limit, 48.5)
        ctrl[w * nu + jaw_m[jaw]] = command
    initialized[w] = 1
    jaw_direction[w] = direction


class WarpArm:
    """Independent per-world payload commands, contacts, brakes and link loads."""

    def __init__(self, plant):
        self.plant = plant
        m = plant.model
        kind = 'arm' if mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, 'arm_yaw') >= 0 else 'gripper'
        arm = Arm(m, kind)
        if not arm.jaws or len(arm.jaws) != 2:
            raise ValueError('A two-jaw payload is required')
        if any(getattr(plant.solver.mjw_model, name).shape[0] != plant.worlds
               for name in ('jnt_stiffness', 'dof_damping', 'qpos_spring')):
            raise ValueError('Payload braking requires independent per-world model arrays')
        self.kind = kind
        # Four angles, enable, jaw PWM and an explicit-angle flag form one
        # command. A jaw-only packet must preserve an in-flight arm target.
        self._commands = np.zeros((plant.worlds, 7), dtype=np.float32)
        self._commands[:, 5] = 1500.
        sites = m.actuator_trntype == mj.mjtTrn.mjTRN_SITE
        if (np.any(m.actuator_trntype[~sites] != mj.mjtTrn.mjTRN_JOINT)
                or sorted(arm.motors + arm.jaw_motors) != np.flatnonzero(~sites).tolist()):
            raise ValueError("Expected exactly the named arm and jaw joint actuators")
        self.bar = None
        if mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "test_bar") >= 0:
            from .warp_payload import WarpBar
            self.bar = WarpBar(plant)


        def array(x, dtype):
            return wp.array(np.asarray(x), dtype=dtype, device=plant.device)
        def index(joints, source):
            return array(source[joints], int)
        self.arm_q = index(arm.joints, m.jnt_qposadr)
        self.arm_v = index(arm.joints, m.jnt_dofadr)
        self.arm_j = array(arm.joints, int)
        self.arm_m = array(arm.motors, int)
        self.jaw_q = index(arm.jaws, m.jnt_qposadr)
        self.jaw_v = index(arm.jaws, m.jnt_dofadr)
        self.jaw_j = array(arm.jaws, int)
        self.jaw_m = array(arm.jaw_motors, int)
        finger = np.full(m.ngeom, -1, dtype=np.int32)
        for geom, side in arm._finger.items():
            finger[geom] = side
        self.fingers = array(finger, int)
        self.body_ids = array([[int(base) + body - 1 for body in arm.bodies] for base in plant.ids], int)
        self.centers = array(m.body_ipos[arm.bodies], wp.vec3)
        self.drag = array([arm.drag_gain[i] for i in arm.bodies], wp.vec3)
        self.buoyant = array([arm.buoyant_mass[i] for i in arm.bodies], float)
        self.radii = array([arm.immersion_radius[i] for i in arm.bodies], float)
        self.gravity = wp.vec3(*m.opt.gravity)
        self.targets = wp.zeros((plant.worlds, 4), dtype=float, device=plant.device)
        self.commands = array(self._commands, float)
        self.reset_pending = wp.ones(plant.worlds, dtype=int, device=plant.device)
        self.last_enabled = wp.full(plant.worlds, -1, dtype=int, device=plant.device)
        self.jaw_targets = wp.zeros((plant.worlds, 2), dtype=float, device=plant.device)
        self.jaw_direction = wp.zeros(plant.worlds, dtype=int, device=plant.device)
        self.initialized = wp.zeros(plant.worlds, dtype=int, device=plant.device)
        self.links = len(arm.bodies)

    def _world(self, world):
        if type(world) is not int or not 0 <= world < self.plant.worlds:
            raise ValueError('Invalid payload world')

    def reset(self, world):
        """Stop one payload and reseed its controller on the next step."""
        self.command(world, enabled=False)
        self.reset_pending[world:world + 1].fill_(1)

    def command(self, world, joints=None, pwm=1500, enabled=True):
        """Update only one world's changed command. Return bytes transferred."""
        self._world(world)
        if type(enabled) is not bool or type(pwm) is not int:
            raise ValueError("Expected boolean enable and integer PWM")
        row = self._commands[world].copy()
        if joints is not None:
            if self.kind != "arm":
                raise ValueError("Joint targets require an arm")
            row[:4] = joint_targets(joints)
            row[6] = 1.
        if not enabled:
            row.fill(0.)
        row[4:6] = enabled, min(max(pwm, 1100), 1900) if enabled else 1500
        if np.array_equal(row, self._commands[world]):
            return 0
        self.commands[world:world+1].assign(row.reshape(1, -1))
        self._commands[world] = row
        return row.nbytes

    def launch(self, state):
        """Enqueue one independent controller and link load per world."""
        p, m, d = self.plant, self.plant.solver.mjw_model, self.plant.data
        c = d.contact
        wp.launch(_controls, p.worlds, device=p.device, inputs=[
            state.joint_q, state.joint_qd, p.model.nq, p.model.nv, p.model.nu,
            self.arm_q, self.arm_v, self.arm_j, self.arm_m, self.jaw_q, self.jaw_v,
            self.jaw_j, self.jaw_m, self.fingers, self.targets, self.commands,
            self.reset_pending, self.last_enabled, self.jaw_targets,
            self.jaw_direction, self.initialized, p.dt, m.jnt_stiffness, m.dof_damping,
            m.qpos_spring, p.control.mujoco.ctrl, d.xanchor, d.xaxis, int(m.opt.cone),
            d.nacon, c.worldid, c.geom, c.pos, c.frame, c.friction, c.dim, c.efc_address,
            c.adhesion, d.efc.force])
        wp.launch(link_loads, (p.worlds, self.links), device=p.device, inputs=[
            self.body_ids, state.body_q, state.body_qd, state.body_f, self.centers, self.drag,
            self.buoyant, self.radii, p.hull.currents, self.gravity, p.hull.surface])
        if self.bar is not None:
            self.bar.launch(p, state)
