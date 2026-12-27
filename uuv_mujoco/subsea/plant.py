"""Allocation, the direct-force controller and the public local plant API."""
from __future__ import annotations

import mujoco as mj
import numpy as np

from ..actuator_layout import channel_indices
from .arm import Arm
from .scene import Scene, SceneConfig


BAR_DRAG = 1.8
BAR_WATER_DENSITY = 1000.


def apply_bar_load(model, data, body, current, surface):
    """Scale the assumed watertight block loads by its vertical span in water."""
    from ..physics.hydrostatic_fraction_helpers import submerged_fraction_linear

    geom = model.geom("test_bar_grip")
    height = float(surface(data.xipos[body], float(data.time)))
    if not np.isfinite(height):
        raise ValueError("Bar water height must be finite")
    # A linear waterline approximation is exact for the upright rectangular bar.
    half_height = np.abs(data.geom_xmat[geom.id, 6:9]) @ geom.size
    fraction = submerged_fraction_linear(height - data.geom_xpos[geom.id, 2], half_height)
    velocity = data.joint("test_bar_free").qvel[:3] - current
    force = data.xfrc_applied[body]
    force[:3] = -BAR_DRAG * fraction * velocity * np.abs(velocity)
    force[2] -= fraction * 8. * np.prod(geom.size) * BAR_WATER_DENSITY * model.opt.gravity[2]


class Allocation:
    """Resolve body wrench commands against the assembled actuator sites."""

    def _configure(self, scene):
        self.scene, self.config = scene, scene.config
        m = self.model = scene.model
        self.base = m.body("base_link").id
        self.current = np.array(self.config.current, dtype=float)
        hull = self.scene.hull
        self.channels = hull.motors
        names = tuple(m.actuator(i).name for i in range(m.nu))
        self.indices = np.asarray(channel_indices(names, self.channels))
        self.axes = np.asarray(hull.axes)
        self._linear, self._quad = np.asarray(hull.linear), np.asarray(hull.quadratic)
        # Each site motor applies its own force and moment in MuJoCo. This matrix
        # allocates the requested body wrench, and is never applied again as xfrc.
        sites = m.actuator_trnid[self.indices, 0]
        if (np.any(m.actuator_trntype[self.indices] != mj.mjtTrn.mjTRN_SITE)
                or np.any(m.site_bodyid[sites] != self.base)
                or not np.allclose(m.site_quat[sites], (1, 0, 0, 0))):
            raise ValueError("Expected force motors on hull-local, aligned sites")
        force = m.actuator_gear[self.indices, :3]
        moment = np.cross(m.site_pos[sites] - m.body_ipos[self.base], force)
        self.allocation = np.hstack((force, moment)).T
        if np.linalg.matrix_rank(self.allocation[self.axes]) != len(self.axes):
            raise ValueError("Motor layout cannot control the declared directions")
        self._inverse = np.linalg.pinv(self.allocation[self.axes])
        self._lag = -np.expm1(-m.opt.timestep / .055)
        self._velocity = np.zeros(6)

    @property
    def position(self):
        return self.data.joint("world_joint").qpos[:3]

    @property
    def rotation(self):
        return self.data.xmat[self.base].reshape(3, 3)

    @property
    def velocity(self):
        return self.data.joint("world_joint").qvel

    def set_forces(self, forces):
        command = np.asarray(forces, dtype=float)
        if command.shape != self.demand.shape or not np.isfinite(command).all():
            raise ValueError("Expected one finite force per thruster")
        limit = self.scene.hull.max_force
        self.demand[:] = np.clip(command, -limit, limit) if self.enabled else 0.

    def wrench(self, desired):
        target = np.asarray(desired, dtype=float)
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ValueError("A body wrench contains six finite values")
        self.set_forces(self._inverse @ target[self.axes])

    def contact_forces(self):
        """Share solved geometry IDs and normal forces between scoring and replay."""
        for a, b, _, _, force in self.arm.solved_contacts(self.data):
            if force > 1.e-6:
                yield int(a), int(b), force

    def contacts(self):
        """Return actual solver contact forces, with geometry identity."""
        for a, b, force in self.contact_forces():
            yield self.model.geom(a).name, self.model.geom(b).name, force


class DirectForces(Allocation):
    """Apply the original submerged trim, drag and motor lag to the runner state."""

    def __init__(self, args, initial):
        self._configure(args.assembly)
        self.bridge_commands = args.ros2
        self.model, self.data = initial.model, initial.data
        self.arm = args.arm or Arm(self.model, "none")
        self._trim()
        self.enabled = True
        self.demand = np.zeros(len(self.channels))

    def _trim(self):
        m, d = self.model, self.data
        # Fixed trim is selected once at the straight reference pose. It does
        # not follow moving links, so moving the arm changes the net moment.
        self.displacement = m.body_mass[self.base] + sum(
            m.body_mass[i] for i in range(1, m.nbody) if m.body(i).name.startswith("prop_"))
        self.lift_offset = np.array((0., 0., .020 if self.config.vehicle != "scout" else .012))
        if self.config.trim:
            moment = self.lift_offset * self.displacement
            for body, lift in self.arm.buoyant_mass.items():
                apparent = m.body_mass[body] - lift
                moment[:2] += (d.xipos[body] - d.xipos[self.base])[:2] * apparent
                self.displacement += apparent
            self.lift_offset = moment / self.displacement

    def drag(self, body_velocity):
        return -(self._linear + self._quad * np.abs(body_velocity)) * body_velocity

    def apply_hull(self):
        m, d, root = self.model, self.data, self.base
        d.xfrc_applied.fill(0)
        rot = self.rotation
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, root, self._velocity, 0)
        body_vel = np.concatenate((rot.T @ (self._velocity[3:] - self.current),
                                   rot.T @ self._velocity[:3]))
        drag = self.drag(body_vel)
        lift = -m.opt.gravity[2] * self.displacement
        if self.config.live_instruments:
            # Linear immersion of the hull over a nominal 30 cm vertical span.
            lift *= np.clip((.15 - self.position[2]) / .30, 0., 1.)
        x, y, _ = rot @ self.lift_offset
        d.xfrc_applied[root, :3] = rot @ drag[:3]
        d.xfrc_applied[root, 2] += lift
        d.xfrc_applied[root, 3:] = rot @ drag[3:] + (y*lift, -x*lift, 0.)

    def _motor_forces(self):
        if self.enabled:
            old = self.data.ctrl[self.indices]
            self.data.ctrl[self.indices] = old + self._lag * (self.demand - old)
        else:
            self.data.ctrl[self.indices] = 0.

    def prepare_step(self, runtime):
        live = getattr(runtime, "live", None)
        if (self.bridge_commands or runtime.raw_pwm_mode) and (live is None or live.mission is None):
            targets = [runtime.thr_target[name] for name in self.channels]
            self.set_forces(np.asarray(targets) * self.scene.hull.max_force)
        self.apply_hull()
        self._motor_forces()


def attach_direct_forces(args, initial, runtime):
    """Bind a force adapter only. The runner owns integration, contacts and time."""
    from ..station_setup import supports_assembly

    if not supports_assembly(args.engine, args.device) or initial.model.opt.timestep != args.setup.direct_force_dt:
        raise ValueError("Direct forces require SolverMuJoCo and the selected timestep")
    runtime.direct_forces = DirectForces(args, initial)
    if getattr(runtime, "payload", None) is not None:
        runtime.payload.current = runtime.direct_forces.current


class Plant:
    """Own one SolverMuJoCo assembly using the original direct-force controls."""

    def __init__(self, config: SceneConfig | Scene, *, device="cpu"):
        self._device = device
        self._config = config.config if isinstance(config, Scene) else config
        self._profile = (config.profile if isinstance(config, Scene) else None) or "bluerov2_cfd"
        self._release = None
        self.reset()

    def reset(self):
        from contextlib import ExitStack
        from weakref import finalize
        from .mission_runtime import open_mission

        with ExitStack() as resources:
            plant = resources.enter_context(open_mission(self._config, controller="direct-force", device=self._device,
                                                         physics_profile=self._profile))
            self.close()
            self._plant = plant
            self._release = finalize(self, resources.pop_all().close)

    def close(self):
        """Release the observer and solver. Existing callers may also rely on finalization."""
        if self._release is not None:
            self._release()

    def __getattr__(self, name):
        # Model, data, arm, clock and controller state all belong to the assembly.
        return getattr(object.__getattribute__(self, "_plant"), name)

    @property
    def current(self):
        return self.runtime.direct_forces.current

    @property
    def displacement(self):
        return self.runtime.direct_forces.displacement

    @property
    def lift_offset(self):
        return self.runtime.direct_forces.lift_offset

    def _loads(self):
        """Inspect original loads at the current pose without advancing time."""
        self.runtime.direct_forces.apply_hull()
        if getattr(self.runtime, "payload", None) is not None:
            self.runtime.payload.apply()

    def enable(self):
        if not self._release.alive:
            raise RuntimeError("Plant is closed")
        self._plant.enable()

    def stop(self):
        self._plant.stop()

    def set_forces(self, forces):
        self._plant.set_forces(forces)

    def wrench(self, desired):
        self._plant.wrench(desired)

    def drag(self, body_velocity):
        return self._plant.drag(body_velocity)

    def step(self, count=1, *, after_step=None):
        if not self._release.alive:
            raise RuntimeError("Plant is closed")
        self._plant.step(count, after_step=after_step)

    def contact_forces(self):
        return self._plant.contact_forces()

    def contacts(self):
        return self._plant.contacts()
