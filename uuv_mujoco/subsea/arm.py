"""Synthetic subsea manipulator; dimensions and hydrodynamics are assumptions.

PWM above 1530 opens, below 1470 closes, and neutral stops.
"""
import itertools
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ..physics.hydrostatic_fraction_helpers import submerged_fraction_ellipsoid

_LIMITS = np.array([[-1.2, 1.2], [-1.0, 1.0], [-1.4, 1.4], [-3.0, 3.0]])
_NAMES = ('yaw', 'shoulder', 'elbow', 'roll')


def joint_targets(joints):
    """Share actuator travel and the conservative folded-arm stop across devices."""
    from .arm_envelope import MIN_FOLD
    value = np.asarray(joints, dtype=float)
    if value.shape != (4,) or not np.isfinite(value).all():
        raise ValueError("joints must contain four finite angles")
    target = np.clip(value, _LIMITS[:, 0], _LIMITS[:, 1])
    target[2] = max(target[2], MIN_FOLD - target[1])
    return target


def add_arm(root: ET.Element, base: ET.Element, kind: str, *, legacy_contacts=False) -> None:
    if kind not in ('none', 'gripper', 'arm'):
        raise ValueError(f'Unknown arm kind: {kind}')
    if kind == 'none':
        return
    actuators = root.find('actuator')
    if actuators is None:
        raise ValueError('MJCF actuator section is required')
    parent = ET.SubElement(base, 'body', name='arm_mount', pos=' '.join(map(str, MOUNTS[kind])))
    ET.SubElement(parent, "geom", name="arm_mount_geom", type="box",
                  pos=".065 0 0" if kind == "gripper" else "0 0 0",
                  size=".013 .026 .026" if kind == "gripper" else ".025 .035 .025",
                  mass=".10" if kind == "gripper" else ".25", rgba=".12 .17 .19 1",
                  contype="0", conaffinity="0")
    for side in ((-1, 1) if kind == "arm" else ()):
        _finish(parent, f"arm_base_plate_{side}", "box", f"-.058 {side*.045} .001",
                ".079 .009 .007", ".17 .21 .23 1")
        _finish(parent, f"arm_mount_bolt_{side}", "cylinder", f"-.014 {side*.045} .011",
                ".005 .004", ".65 .67 .67 1")
    if kind == "arm":
        _finish(parent, "arm_clamp", "box", "0 0 -.019", ".027 .056 .009", ".2 .26 .28 1")
        for i, (name, axis, length) in enumerate(zip(_NAMES, ('0 0 1', '0 1 0', '0 1 0', '1 0 0'), (.10, .10, .10, .0))):
            link = ET.SubElement(parent, 'body', name='arm_' + name, pos='0 0 0' if i == 0 else '.10 0 0')
            ET.SubElement(link, 'joint', name='arm_' + name, type='hinge', axis=axis, range=f'{_LIMITS[i,0]} {_LIMITS[i,1]}', damping='.2', armature='.01')
            ET.SubElement(link, 'geom', name='arm_' + name + '_housing', type='sphere', size='.023', mass='.20', rgba='.22 .27 .29 1', contype='1', conaffinity='1')
            rpy = ("0 0 0", "1.5707963 0 0", "1.5707963 0 0", "0 1.5707963 0")[i]
            _finish(link, f"arm_{name}_collar", "cylinder", "0 0 0", ".024 .018",
                    ".28 .35 .37 1", rpy)
            axis_v = np.fromstring(axis, sep=" ")
            for sign in (-1, 1):
                cap = " ".join(map(str, sign * .019 * axis_v))
                pin = " ".join(map(str, sign * .022 * axis_v))
                _finish(link, f"arm_{name}_cap_{sign}", "cylinder", cap, ".018 .002",
                        ".62 .66 .63 1", rpy)
                _finish(link, f"arm_{name}_pin_{sign}", "cylinder", pin, ".006 .0015",
                        ".085 .106 .11 1", rpy)
            if length:
                ET.SubElement(link, 'geom', name='arm_' + name + '_link', type='capsule', fromto=f'0 0 0 {length} 0 0', size='.014', mass='.18', rgba='.12 .18 .20 1', contype='1', conaffinity='1')
                for j in (-1, 1):
                    _finish(link, f"arm_{name}_clevis_{j}", "box", f".05 {j*.013} 0",
                            ".037 .003 .009", ".84 .53 .081 1")
                _finish(link, f"arm_{name}_wiring", "capsule", ".05 0 .014",
                        ".0028 .034", ".039 .058 .064 1", "0 1.5707963 0")
            ET.SubElement(actuators, 'motor', name='arm_' + name + '_motor', joint='arm_' + name, ctrllimited='true', ctrlrange='-8 8')
            parent = link
    contact = root.find('contact')
    if contact is None:
        contact = ET.SubElement(root, 'contact')
    arm_bodies = [b.attrib['name'] for b in base.iter('body') if (b.get('name') or '').startswith('arm_')]
    for body in arm_bodies:
        # Only the fixed shoe and its coaxial bearing share the mounting seat.
        if not legacy_contacts and body not in ("arm_mount", "arm_yaw"):
            continue
        ET.SubElement(contact, 'exclude', body1=base.attrib['name'], body2=body)
    _newton(root, parent, actuators, contact)


# R3 assembly datum. Lengths are SI. The outer pin bores are at +/-20 mm,
# 236.782 mm from the STL origin. The middle pin slides in both slotted jaws.
PIVOT_X = .235
_PIVOT_Y = .020
_TIP = .067
_THROAT = .050
_TRAVEL = .0135
_PIN = .000130
_MAX_ANGLE = (np.arctan2(_TRAVEL-_PIN, _PIVOT_Y)
              + np.arcsin(_PIN / np.hypot(_TRAVEL-_PIN, _PIVOT_Y)))
MOUNTS = {"gripper": (.034, -.092, -.077), "arm": (.20, 0., -.105)}


def tool_reach(kind):
    """Straight reach from the vehicle origin to the intended grasp plane."""
    if kind not in MOUNTS:
        raise ValueError("A grasp plane requires a gripper")
    return MOUNTS[kind][0] + (.30 if kind == "arm" else 0.) + PIVOT_X + _THROAT


def _stroke(theta):
    return (_PIVOT_Y * np.sin(theta) - _PIN) / np.cos(theta) + _PIN


def _tip_offset(theta):
    # The tips interleave. This is a nominal working aperture derived from
    # the lead screw position, not clearance at any particular tooth.
    return (.031 / _TRAVEL) * _stroke(theta)


def _finish(parent, name, shape, pos, size, color, euler="0 0 0"):
    return ET.SubElement(parent, "geom", name=name, type=shape, pos=pos, euler=euler,
                         size=size, mass="0", contype="0", conaffinity="0", rgba=color)


def _coarse_jaw(jaw, label, sign):
    # A low-cost, optional envelope for asset-free tests and CPU comparisons.
    # These points follow the gripping edge in the pin-local CAD section.
    profile = np.array([[.004, -.013], [.014, -.017], [.026, -.0165], [.036, -.0177],
                        [.048, -.0205], [.057, -.0255], [.067, -.0322]])
    for i, ((x, y), (u, v)) in enumerate(itertools.pairwise(profile)):
        angle = np.arctan2(v-y, u-x)
        r = .0058
        center = ((x+u)/2-r*np.sin(angle), sign*((y+v)/2+r*np.cos(angle)))
        ET.SubElement(jaw, "geom", name=label + ("_finger" if not i else f"_finger_{i}"),
                      type="box", pos=f"{center[0]} {center[1]} 0",
                      euler=f"0 0 {sign*angle}", size=f"{np.hypot(u-x, v-y)*.5} {r} .0075",
                      mass="0", friction="1.6 .006 .0005", condim="4", solref=".004 1",
                      solimp=".99 .999 .0005", rgba=".135 .155 .157 1")
    ET.SubElement(jaw, "geom", name=label+"_root", type="capsule",
                  fromto=f"0 0 0 .037 {-sign*.003} 0", size=".007", mass="0",
                  rgba=".135 .155 .157 1")


def _newton(root, parent, actuators, contact):
    tool = ET.SubElement(parent, "body", name="arm_tool")
    ET.SubElement(tool, "geom", name="arm_tool_housing", type="cylinder", pos=".119 0 0",
                  size=".018 .099", mass=".467", rgba=".083 .10 .11 1", euler="0 1.570796327 0")
    ET.SubElement(tool, "geom", name="arm_tool_head", type="box", pos=".224 0 0",
                  size=".013 .027 .012", mass="0", rgba=".083 .10 .11 1")
    ET.SubElement(tool, "site", name="tool_tip", pos=f"{PIVOT_X+_THROAT} 0 0", size=".002")
    piston = ET.SubElement(tool, "body", name="arm_piston")
    ET.SubElement(piston, "inertial", pos=".222 0 0", mass=".027",
                  diaginertia=".000002 .000006 .000006")
    ET.SubElement(piston, "joint", name="newton_stroke", type="slide", axis="1 0 0",
                  range=f"0 {_TRAVEL}", damping=".2", solreflimit=".004 1")
    for side, sign, mass in (("left", 1, .014), ("right", -1, .016)):
        label = "jaw_" + side
        jaw = ET.SubElement(tool, "body", name=label, pos=f"{PIVOT_X} {sign*_PIVOT_Y} 0")
        ET.SubElement(jaw, "joint", name=label + "_joint", type="hinge", axis=f"0 0 {sign}",
                      # Reflected drive inertia and damping are engineering priors.
                      range=f"0 {_MAX_ANGLE}", damping=".75", armature=".025",
                      solreflimit=".004 1", solimplimit=".999 .9999 .00001")
        ET.SubElement(jaw, "inertial", pos=f".0247 {-sign*.008} 0", mass=str(mass),
                      diaginertia=".0000017 .000006 .000007")
        _coarse_jaw(jaw, label, sign)
        ET.SubElement(actuators, "motor", name=label + "_motor", joint=label + "_joint",
                      gear=str(_TIP), ctrllimited="true", ctrlrange="-48.5 48.5")

    # Interleaved fingers fit inside the clevis. Suppress internal collisions
    # also in fixed-base fixtures where the housing is welded to the world.
    for geom in tool.iter("geom"):
        geom.set("contype", "2")
        geom.set("conaffinity", "1")

    # One piston drives two nested jaws. Enforce the pin-slot linkage with
    # MuJoCo constraints. Motors apply the equivalent torques to the hinges.
    ET.SubElement(contact, "exclude", body1="jaw_left", body2="jaw_right")
    eq = root.find("equality")
    if eq is None:
        eq = ET.SubElement(root, "equality")
    solref, solimp = ".004 1", ".999 .9999 .00001"
    ET.SubElement(eq, "joint", name="jaw_link", joint1="jaw_left_joint",
                  joint2="jaw_right_joint", polycoef="0 1 0 0 0", solref=solref, solimp=solimp)
    t = np.linspace(0., _MAX_ANGLE, 100)
    mat = np.column_stack([t**i for i in range(1, 5)])
    coef = np.linalg.lstsq(mat, _stroke(t), rcond=None)[0]
    ET.SubElement(eq, "joint", name="jaw_slot", joint1="newton_stroke", joint2="jaw_left_joint",
                  polycoef="0 " + " ".join(map(str, coef)), solref=solref, solimp=solimp)


def _drag_gain(name, kind):
    """Half rho Cd A along each link axis, with assumed Cd=1 in fresh water."""
    # Areas use the projected envelope of exposed parts, independent of how
    # many visual meshes or convex contact shapes represent them.
    housing = np.pi * .023**2
    if name == "arm_mount":
        width, height, length = (.070, .050, .050) if kind == "arm" else (.052, .052, .026)
        area = (width*height, length*height, length*width)
    elif name == "arm_tool":
        area = (.054*.024, .198*.036 + .026*.024, .198*.036 + .026*.054)
    elif name == "arm_piston":
        area = (np.pi*.003**2, .006*.0135, .006*.0135)
    elif name.startswith("jaw_"):
        area = (.012*.015, .067*.015, .067*.012)
    else:
        side = housing if name == "arm_roll" else housing + .028*(.10-.046)
        area = (housing, side, side)
    return 500. * np.asarray(area)


class Arm:
    def __init__(self, model, kind):
        if kind not in ('none', 'gripper', 'arm'):
            raise ValueError(f'Unknown arm kind: {kind}')
        self.model, self.kind = model, kind
        self.target = np.zeros(4)
        self.pwm = 1500
        self.command_version = 0
        self.enabled = True
        names = list(_NAMES) if kind == 'arm' else []
        self.joints = [model.joint('arm_' + n).id for n in names]
        self.motors = [model.actuator('arm_' + n + '_motor').id for n in names]
        self.jaws = [model.joint('jaw_' + n + '_joint').id for n in ('left', 'right')] if kind != 'none' else []
        self.jaw_motors = [model.actuator('jaw_' + n + '_motor').id for n in ('left', 'right')] if kind != 'none' else []
        self.bodies = [i for i in range(1, model.nbody) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or '').startswith(('arm_', 'jaw_'))]
        self._tool = model.body("arm_tool").id if self.jaws else None
        self._finger = {i: j for i in range(model.ngeom) for j, side in enumerate(("left", "right"))
                        if model.geom(i).name.startswith("jaw_" + side + "_finger")}
        self._jaw_target = None
        self._jaw_direction = 0
        self.drag_gain = {i: _drag_gain(model.body(i).name, kind) for i in self.bodies}
        # A bounding sphere per link is an assumed waterline proxy, not a
        # measured displacement volume. It preserves the full-depth lift.
        self.immersion_radius = {}
        for body in self.bodies:
            geoms = np.flatnonzero(model.geom_bodyid == body)
            radii = [np.linalg.norm(model.geom_pos[g] - model.body_ipos[body]) + model.geom_rbound[g]
                     for g in geoms]
            self.immersion_radius[body] = max([.001, *radii])
        if kind == "arm":
            # Keep the revision 2 plate and wrist cap as wet envelope proxies.
            # Decorative fittings carry no displacement and cannot resize them.
            self.immersion_radius[model.body("arm_mount").id] = (
                np.linalg.norm([.058, .045, .001]) + np.linalg.norm([.079, .009, .007]))
            self.immersion_radius[model.body("arm_roll").id] = .019 + np.hypot(.018, .002)
        self.buoyant_mass = {i: model.body_mass[i] / 1.1 for i in self.bodies}
        for name in ('arm_tool', 'arm_piston', 'jaw_left', 'jaw_right'):
            if kind != 'none':
                body = model.body(name).id
                self.buoyant_mass[body] = model.body_mass[body] * (.257 / .524)

        # Keep one velocity buffer per link. MuJoCo writes all six components.
        self._links = self.bodies
        if self.bodies and self.bodies[-1] - self.bodies[0] + 1 == len(self.bodies):
            self._links = slice(self.bodies[0], self.bodies[-1] + 1)
        self._velocity = np.empty((len(self.bodies), 6))
        self._wet = np.ones((len(self.bodies), 1))
        self._gain = np.asarray([self.drag_gain[i] for i in self.bodies])
        self._mass = np.asarray([self.buoyant_mass[i] for i in self.bodies])[:, None]

    def command(self, joints=None, pwm=1500, enabled=True):
        if joints is not None:
            self.target[:] = joint_targets(joints)
        self.pwm = int(np.clip(pwm, 1100, 1900))
        self.enabled = bool(enabled)
        self.command_version += 1

    def solved_contacts(self, data):
        """Read the last solve, including each normal and point in world coordinates."""
        samples = getattr(self, "contact_samples", None)
        if samples is not None:
            yield from samples()
            return
        snapshot = getattr(self, "contact_data", None)
        if snapshot is not None:
            data = snapshot
        wrench = np.empty(6)
        for k, contact in enumerate(data.contact):
            mujoco.mj_contactForce(self.model, data, k, wrench)
            yield contact.geom1, contact.geom2, contact.pos, contact.frame[:3], float(wrench[0])

    def _closing_limits(self, data):
        """Cap proximal closing force using the last actual contact lever arm.

        Both ratings are interpreted as the sum of opposing normal forces.
        This is a bounded force controller, not a measured motor-current law.
        """
        limits = [48.5, 48.5]
        torques, loads = [0., 0.], [0., 0.]
        for geom1, geom2, position, normal, normal_force in self.solved_contacts(data):
            for geom in (geom1, geom2):
                i = self._finger.get(geom)
                if i is None:
                    continue
                joint = self.jaws[i]
                # Each serration can carry a different share of the reaction.
                # Use the normal's perpendicular lever about the actual hinge.
                rx, ry, rz = position - data.xanchor[joint]
                nx, ny, nz = normal
                ux, uy, uz = data.xaxis[joint]
                lever = abs((ry*nz-rz*ny)*ux + (rz*nx-rx*nz)*uy + (rx*ny-ry*nx)*uz)
                torques[i] += lever * normal_force
                loads[i] += normal_force
        for i, load in enumerate(loads):
            if load > 1.e-6:
                limits[i] = min(48.5, 62. * max(.005, torques[i]/load) / _TIP)
        return limits

    def apply(self, data, current, *, surface_height=None):
        current = np.asarray(current, dtype=float)
        if current.shape != (3,) or not np.isfinite(current).all():
            raise ValueError('current must be a finite world velocity')
        if not self.enabled:
            for i, joint in enumerate(self.joints):
                self.target[i] = data.qpos[self.model.jnt_qposadr[joint]]
        for joint, motor, target in zip(self.joints, self.motors, self.target):
            q, v = self.model.jnt_qposadr[joint], self.model.jnt_dofadr[joint]
            data.ctrl[motor] = min(max(30 * (target - data.qpos[q]) - 4 * data.qvel[v], -8), 8) if self.enabled else 0
        if self.jaws:
            positions = [_tip_offset(data.qpos[self.model.jnt_qposadr[j]]) for j in self.jaws]
            direction = (1 if self.pwm > 1530 else -1 if self.pwm < 1470 else 0) if self.enabled else 0
            if self._jaw_target is None or not direction or direction != self._jaw_direction:
                self._jaw_target = np.array(positions)
            else:
                # 13.5 mm piston travel maps to 31 mm per finger in 1.6 s.
                delta = direction * (.031 / 1.6) * self.model.opt.timestep
                self._jaw_target = np.clip(self._jaw_target + delta, -.01325, .031)
            self._jaw_direction = direction
            contacts = getattr(self, "contact_data", None)
            limits = self._closing_limits(data if contacts is None else contacts)
            for i, (joint, motor) in enumerate(zip(self.jaws, self.jaw_motors)):
                q, v = self.model.jnt_qposadr[joint], self.model.jnt_dofadr[joint]
                force = 2000 * (self._jaw_target[i] - positions[i]) - 8 * _TIP * data.qvel[v]
                if direction and 0. < self._jaw_target[i] < .031:
                    # Follow constant lead-screw speed through a nonlinear slot.
                    theta = data.qpos[q]
                    omega = direction * (_TRAVEL/1.6) * np.cos(theta)**2 / (_PIVOT_Y - _PIN*np.sin(theta))
                    force += (self.model.dof_damping[v] / _TIP + 8 * _TIP) * omega
                data.ctrl[motor] = min(max(force, -limits[i]), 48.5) if self.enabled else 0
        if not self.bodies:
            return
        wet = self._wet
        wet.fill(1.)
        for i, body in enumerate(self.bodies):
            if surface_height is not None:
                center = data.xipos[body]
                height = float(surface_height(center, float(data.time)))
                if not np.isfinite(height):
                    raise ValueError('surface height must be finite')
                wet[i, 0] = submerged_fraction_ellipsoid(height - center[2], self.immersion_radius[body])
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, body, self._velocity[i], 0)
        # Batch the same link-local drag calculation while preserving force order.
        rotation = data.xmat[self._links].reshape(-1, 3, 3)
        linear = self._velocity[:, 3:] - current
        relative = (rotation.swapaxes(1, 2) @ linear[:, :, None])[:, :, 0]
        resistance = self._gain * relative * np.abs(relative)
        angular = self._velocity[:, :3]
        load = data.xfrc_applied[self._links]
        load[:, :3] -= wet * (rotation @ resistance[:, :, None])[:, :, 0]
        load[:, :3] -= wet * self._mass * self.model.opt.gravity
        load[:, 3:] += -.02 * wet * angular * np.abs(angular)
        data.xfrc_applied[self._links] = load

    def state(self, data):
        positions = [float(data.qpos[self.model.jnt_qposadr[j]]) for j in self.joints]
        aperture = 0.0 if not self.jaws else 1000 * float(sum(_tip_offset(data.qpos[self.model.jnt_qposadr[j]]) for j in self.jaws))
        return {'joints': positions, 'aperture_mm': float(np.clip(aperture, 0., 62.)),
                'piston_mm': float(data.joint("newton_stroke").qpos[0])*1000 if self.jaws else None,
                'pwm': self.pwm, 'enabled': self.enabled}
