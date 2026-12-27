"""Optional manipulator loads on the normal vehicle step and FCU link."""
import time

import mujoco
import numpy as np

from .bridge.plant_link import PlantLink
from .station_setup import TOOL_PACKET
from .subsea.arm import Arm


class ToolLink(PlantLink):
    """Read auxiliary commands on the existing local heartbeat socket."""

    tool_stamp = -1.
    target = None
    jaw_pwm = 1500
    joint_stamp = -1.
    active_since = None

    def _auxiliary(self, packet, now):
        if len(packet) != TOOL_PACKET.size:
            return super()._auxiliary(packet, now)
        tag, stamp, pwm, move, *angles = TOOL_PACKET.unpack(packet)
        if tag != b"TOOL":
            return False
        if (self.armed and max(self.armed_since, self.tool_stamp) < stamp <= now and now - stamp < .25
                and pwm in (1100, 1500, 1900) and np.isfinite(angles).all()):
            # A single poll may drain a joint move followed by a jaw hold.
            # Keep their ages separate so a hold cannot renew an old move.
            self.tool_stamp = stamp
            if move:
                self.joint_stamp = stamp
                self.target = angles
            self.jaw_pwm = pwm
        return True

    def dispatch(self, payload, now, armed):
        if armed and self.reference:
            self.tool_stamp = now
            self.target = None
            self.jaw_pwm = 1500
            return
        if armed:
            if self.active_since != self.armed_since:
                if payload.enabled:
                    payload.stop()
                self.active_since = self.armed_since
            payload.enable()
            if self.tool_stamp > self.armed_since and 0 <= now - self.tool_stamp < .25:
                move = self.joint_stamp > self.armed_since and 0 <= now - self.joint_stamp < .25
                if self.target is not None or self.jaw_pwm != payload.arm.pwm:
                    payload.arm.command(self.target if move else None, self.jaw_pwm)
            elif payload.arm.pwm != 1500:
                payload.arm.command(pwm=1500)
        else:
            # A fresh heartbeat may outlive the servo stream. Drop every command
            # from the interrupted interval, including a delayed datagram.
            self.tool_stamp = max(self.tool_stamp, now)
            self.jaw_pwm = 1500
            if payload.enabled:
                payload.stop()
        self.target = None


def prepare_arm(args, initial, profile):
    """Split the neutral subtree displacement once at the open, straight pose."""
    if args.setup.tool == "none":
        return None
    model, data = initial.model, initial.data
    arm = Arm(model, args.setup.tool)
    for joint in arm.jaws:
        data.qpos[model.jnt_qposadr[joint]] = model.jnt_range[joint, 1]
    data.joint("newton_stroke").qpos[0] = model.joint("newton_stroke").range[1]
    mujoco.mj_forward(model, data)
    base = initial.base_id
    total = model.body_subtreemass[base]
    remaining = total - sum(arm.buoyant_mass.values())
    apparent = np.zeros(3)
    for body, lift in arm.buoyant_mass.items():
        apparent += (model.body_mass[body] - lift) * (data.xipos[body] - data.xipos[base])
    shift = data.xmat[base].reshape(3, 3).T @ apparent / remaining
    profile["buoyancy_scale"] *= remaining / total
    for axis, value in zip("xy", shift[:2]):
        profile[f"cob_{axis}_offset"] = profile.get(f"cob_{axis}_offset", 0.) + float(value)
    arm.command(enabled=False)
    return arm


class Payload:
    """A passive brake holds the last pose when the FCU disarms or goes stale."""

    def __init__(self, arm, owner, physics, integrator):
        self.arm = arm
        self.owner = owner
        self.wrench = physics.underwater_wrench_runtime
        self.current = self.wrench.hydrodynamics.water_current_world
        self.link = getattr(owner.get_ros_bridge(), "_plant_link", None)
        # Only the resident plant computes payload loads on the device.
        # CUDA with host loads uses the same arm and brake updates as CPU.
        self.device = integrator if getattr(integrator, "resident_loads", False) else None
        self.uploaded_version = -1
        self.enabled = False
        self.arm.contact_samples = getattr(integrator, "contact_samples", None)
        self.arm.contact_data = getattr(integrator, "contact_data", None)
        if self.arm.contact_data is None and self.arm.contact_samples is None:
            raise RuntimeError("SolverMuJoCo did not provide solved contacts")
        self.sample = mujoco.mj_name2id(owner.model, mujoco.mjtObj.mjOBJ_BODY, "test_bar")
        self.stop()

    def _brake(self, parked):
        arm, model = self.arm, self.owner.model
        if arm.joints:
            q = model.jnt_qposadr[arm.joints]
            model.qpos_spring[q] = self.owner.data.qpos[q]
            model.jnt_stiffness[arm.joints] = 90. if parked else 0.
            model.dof_damping[model.jnt_dofadr[arm.joints]] = 2. if parked else .2

    def enable(self):
        if not self.enabled:
            self._brake(False)
            self.arm.command(self.arm.state(self.owner.data)["joints"] if self.arm.joints else None)
            self.enabled = True

    def stop(self):
        self._brake(True)
        self.arm.command(enabled=False)
        self.enabled = False

    def apply(self):
        owner = self.owner
        if self.link is not None:
            now = time.monotonic()
            transport = owner.get_ros_bridge()._sitl_transport
            elapsed = now - owner.sitl_servo_runtime.last_wall["value"]
            self.link.dispatch(self, now, transport._sitl_vehicle_armed and
                               0 <= elapsed < min(.25, owner.sitl_servo_timeout_s))
        if self.device is not None:
            # The GPU applies impulses, brakes and distributed wet loads every tick.
            # Only a new operator command needs to cross the device boundary.
            arm = self.arm
            if self.uploaded_version != arm.command_version:
                joints = arm.target if arm.joints and arm.enabled else None
                self.device.upload_bytes += self.device.plant.payload.command(0, joints, arm.pwm, arm.enabled)
                self.uploaded_version = arm.command_version
            if not arm.enabled and arm.joints:
                arm.target[:] = owner.data.qpos[owner.model.jnt_qposadr[arm.joints]]
            return
        owner.data.xfrc_applied[self.arm.bodies] = 0.
        environment = getattr(self.wrench.hydrodynamics, "water_environment_runtime", None)
        surface = (environment.surface_height_world_m if environment is not None
                   else lambda position, stamp: self.wrench.water_surface_z)
        self.arm.apply(owner.data, self.current, surface_height=surface)
        if self.sample >= 0:
            from .subsea.plant import apply_bar_load
            apply_bar_load(owner.model, owner.data, self.sample, self.current, surface)
