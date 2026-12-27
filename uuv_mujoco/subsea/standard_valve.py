"""Near-field Pipeline task for Standard with the one-command Newton gripper."""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees, radians, sin

import numpy as np

from .arm import MOUNTS, tool_reach
from .mission_runtime import open_mission
from .pipeline import VALVE
from .scene import SceneConfig

_DT = .002
_TIP = np.array([tool_reach("gripper"), *MOUNTS["gripper"][1:]])
_DEPTH = .055


@dataclass
class _Purchase:
    """Track first-passage angle coverage and consecutive native ticks."""

    streak: int = 0
    bilateral_ticks: int = 0
    gap: int = 0
    longest_gap: int = 0
    hold: int = 0
    purchase_x: float | None = None
    high: float = 0.
    covered: float = 0.
    reached: bool = False

    def update(self, angle, speed, x, bilateral, released):
        self.streak = self.streak + 1 if bilateral else 0
        self.bilateral_ticks += int(bilateral)
        if self.purchase_x is None and self.streak >= 50 and max(self.high, angle) <= 5.:
            self.purchase_x = x
        if self.purchase_x is not None and not self.reached:
            self.gap = 0 if bilateral else self.gap + 1
            self.longest_gap = max(self.longest_gap, self.gap)
            if bilateral:
                self.covered += max(0., min(85., angle) - self.high)
            self.reached = angle >= 85.
        self.high = max(self.high, angle)
        stable = self.reached and released and 85. <= angle <= 95. and abs(speed) <= 5.
        self.hold = self.hold + 1 if stable else 0

    def retreat(self, x):
        return 0. if self.purchase_x is None else self.purchase_x - x

    def success(self, x):
        return (self.covered >= .90 * 85. and self.longest_gap <= 50
                and self.hold >= 1000 and self.retreat(x) >= .50)


class ValveEnv:
    """One fresh CPU assembly per reset. Actions are axial rate, roll rate and grip."""

    action_names = ("approach", "turn", "grip")
    action_dim = len(action_names)
    action_dt = .2
    horizon = 75

    def __init__(self, *, fixture="normal"):
        if fixture not in ("normal", "locked", "disabled"):
            raise ValueError("Unknown valve test fixture")
        self.fixture = fixture
        self._context = None
        self.done = True

    def close(self):
        if self._context is not None:
            self._context.__exit__(None, None, None)
            self._context = None
        self.done = True

    def reset(self, seed: int):
        self.close()
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.axial = -float(rng.uniform(.12, .18))
        self.roll_target = 0.
        self.initial = np.array(VALVE) - _TIP + [self.axial, rng.uniform(-.018, .018),
                                                 -_DEPTH + rng.uniform(-.015, .015)]
        config = SceneConfig(vehicle="standard", tool="gripper", sonar=False, hardware=False,
                             precise_jaws=False, locked=self.fixture == "locked",
                             jaw_contact=self.fixture != "disabled", valve_start=tuple(self.initial))
        ctx = open_mission(config, controller="direct-force", device="cpu",
                           physics_profile="bluerov2_cfd")
        self.plant = p = ctx.__enter__()
        self._context = ctx
        try:
            self._initialize(p)
            return self._observation()
        except BaseException:
            self.close()
            raise

    def _initialize(self, p):
        m, d = p.model, p.data
        if (m.opt.timestep != _DT or p.tick or p.arm.joints or len(p.channels) != 6
                or p.identity["device_actual"] != "cpu" or m.opt.gravity[2] != -9.81):
            raise RuntimeError("Unexpected task assembly")
        self.valve = d.joint("valve")
        self.stroke = d.joint("newton_stroke").qpos
        self.handle = m.geom("valve_handle").id
        self.fingers = {i: side for i in range(m.ngeom) for side, label in enumerate(("left", "right"))
                        if m.geom(i).name.startswith(f"jaw_{label}_finger")}
        if (d.ncon or self.stroke[0] < .013 or self.valve.qpos[0] != 0.
                or not np.allclose(p.position, self.initial, atol=1.e-6, rtol=0.)):
            raise RuntimeError("Expected clear, open start and untouched valve")
        p.enable()
        self.score = _Purchase()
        self.bilateral = False
        self.aligned = False
        self.peak = self.load = 0.
        self.loads = [0., 0.]
        self.fault = ""
        self.done = False
        self.steps = 0

    @property
    def angle(self):
        return degrees(self.valve.qpos[0])

    @property
    def roll(self):
        rot = self.plant.rotation
        return atan2(rot[2, 1], rot[2, 2])

    def _error(self):
        p = self.plant
        target = np.array(VALVE) + (self.axial, _DEPTH*sin(self.roll), -_DEPTH*cos(self.roll))
        return target - p.position - p.rotation @ _TIP

    def _servo(self, approach, turn):
        p = self.plant
        self.axial = float(np.clip(self.axial + .02 * (.13 if approach > 0 else .32) * approach,
                                   -.65, .0))
        self.roll_target = float(np.clip(self.roll_target + .02 * .48 * turn, 0., radians(92)))
        rot, v = p.rotation, p.velocity
        # Follow the measured roll around the lever, including the off-axis mount.
        velocity = v[:3] + rot @ np.cross(v[3:], _TIP + [0., 0., _DEPTH])
        force = rot.T @ (440. * self._error() - 119. * velocity)
        drag = p.drag(np.concatenate((rot.T @ v[:3], v[3:])))
        roll = 21. * (self.roll_target - self.roll) - 2.9 * v[3] + 1.8 * sin(self.roll)
        yaw = 21. * rot[0, 1] - 4. * v[5]
        p.wrench(np.array([*force, roll, 0., yaw]) - drag)

    def _sample(self):
        p = self.plant
        angle = self.angle
        if not (np.isfinite(p.data.qpos).all() and np.isfinite(p.data.qvel).all()):
            raise RuntimeError("Invalid rigid state")
        axis = (0., cos(radians(angle)), sin(radians(angle)))
        loads = [0., 0.]
        total = 0.
        for a, b, point, normal, force in p.arm.solved_contacts(p.data):
            if not np.isfinite(force):
                raise RuntimeError("Invalid solved contact force")
            if force <= 1.e-6:
                continue
            total += force
            if b == self.handle:
                a, b, normal = b, a, -normal
            if a != self.handle or b not in self.fingers:
                self.fault = f"collision {p.model.geom(a).name}/{p.model.geom(b).name}"
                continue
            side = self.fingers[b]
            sign = 1 if side == 0 else -1
            if (sign * np.dot(normal, axis) > .5
                    and sign * np.dot(point - VALVE, axis) > .010):
                loads[side] += float(force)
        self.load = float(total)
        self.loads = loads
        self.peak = max(self.peak, self.load)
        if total > 500.:
            self.fault = "overload"
        self.bilateral = min(loads) >= .5
        self.score.update(angle, degrees(self.valve.qvel[0]), float(p.position[0]),
                          self.bilateral, total == 0. and self.stroke[0] >= .9 * .0135)

    @property
    def phase(self):
        if not self.aligned:
            return "approach"
        if self.score.purchase_x is None:
            return "grip"
        if not self.score.reached:
            return "turn"
        return "retreat" if self.clear else "release"

    @property
    def clear(self):
        return self.load == 0. and self.stroke[0] >= .0125

    def reference_action(self):
        """Feedback baseline only. Never called by the environment transition."""
        if not self.aligned:
            return np.array([1., 0., -1.])
        if self.score.reached and self.angle >= 87.:
            return np.array([-float(self.clear), 0., -1.])
        return np.array([0., float(self.score.streak >= 150 or self.roll_target > 0.), 1.])

    observation_names = (
        "axial_target", "axial_offset", "tracking_x", "tracking_y", "tracking_z",
        "vx", "vy", "vz", "roll_rate", "pitch_rate", "yaw_rate",
        "roll", "pitch_sine", "yaw_error", "roll_target", "angle", "speed",
        "aperture", "left_load", "right_load", "bilateral", "streak",
        "aligned", "purchased", "coverage", "longest_gap", "reached", "clear",
        "hold", "retreat", "time_left",
    )

    def _observation(self):
        p, s = self.plant, self.score
        obs = np.array([
            self.axial / .2, (p.data.site("tool_tip").xpos[0] - VALVE[0]) / .2,
            *(self._error() / .05), *(p.velocity[:3] / .4), *p.velocity[3:],
            self.roll / (np.pi / 2), p.rotation[0, 2] * 5, p.rotation[0, 1] * 5,
            self.roll_target / radians(92), self.angle / 90, self.valve.qvel[0],
            self.stroke[0] / .0135, self.loads[0] / 80, self.loads[1] / 80,
            self.bilateral, s.streak / 150, self.aligned, s.purchase_x is not None,
            s.covered / 85, s.longest_gap / 50, s.reached, self.clear,
            s.hold / 1000, s.retreat(p.position[0]) / .5, 1 - self.steps / self.horizon,
        ], dtype=np.float32)
        if not np.isfinite(obs).all():
            raise RuntimeError("Nonfinite observation")
        return np.clip(obs, -1., 1.)

    def _progress(self):
        """Signed potential increments with no recurring phase bonuses."""
        p, s = self.plant, self.score
        if not self.aligned:
            distance = VALVE[0] - p.data.site("tool_tip").xpos[0]
            return 2 * (1 - np.clip(distance / .20, 0., 1.))
        closure = np.clip((.0135 - self.stroke[0]) / .006, 0., 1.)
        if s.purchase_x is None:
            return 2 + closure + min(s.streak / 50, 1.)
        progress = 4 + 4 * s.covered / 85
        if s.reached:
            progress += 1 - closure + min(s.hold / 1000, 1.)
            progress += 2 * np.clip(s.retreat(p.position[0]) / .50, 0., 1.)
        return progress

    def _info(self, success, truncated):
        p, s = self.plant, self.score
        reason = self.fault or ("success" if success else "timeout" if truncated else "running")
        return dict(
            seed=self.seed, success=success, unsafe=bool(self.fault), reason=reason,
            phase=self.phase, physics_steps=int(p.tick), elapsed_s=p.tick * _DT,
            angle_deg=self.angle, max_angle_deg=s.high, speed_deg_s=degrees(self.valve.qvel[0]),
            bilateral=self.bilateral, bilateral_s=s.bilateral_ticks * _DT,
            coverage_deg=s.covered, longest_gap_s=s.longest_gap * _DT, hold_s=s.hold * _DT,
            purchase_x_m=s.purchase_x, retreat_m=s.retreat(float(p.position[0])),
            peak_force_n=self.peak, load_n=self.load, finger_loads_n=self.loads,
            roll_deg=degrees(self.roll), target_deg=degrees(self.roll_target),
            stroke_m=float(self.stroke[0]), pwm=p.arm.pwm, axial_target_m=self.axial,
            position_m=p.position.tolist(), tip_m=p.data.site("tool_tip").xpos.tolist(),
            demand_n=p.demand.tolist(), applied_n=p.data.ctrl[p.indices].tolist(),
        )

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset before stepping")
        a = np.asarray(action, dtype=float)
        if a.shape != (3,) or not np.isfinite(a).all() or np.any(np.abs(a) > 1.):
            raise ValueError("Expected three finite commands in [-1,1]")
        p, s = self.plant, self.score
        before = self._progress()
        approach, turn, grip = a
        # Docking interlocks only restrict commands. No positive turn or
        # withdrawal is generated by advancing the phase or the clock.
        if not self.aligned:
            grip = -1.
        elif not (s.reached and self.clear):
            approach = 0.
        if s.purchase_x is None or (s.reached and not self.bilateral):
            turn = 0.
        p.arm.command(pwm=round(1500 - 400 * grip))
        for _ in range(10):
            self._servo(approach, turn)
            p.step(10, after_step=self._sample)
            if self.fault:
                break
        self.steps += 1
        if self.axial == 0. and np.linalg.norm(self._error()) <= .002:
            self.aligned = True
        success = bool(s.success(float(p.position[0])) and not self.fault)
        terminated = bool(success or self.fault)
        truncated = self.steps == self.horizon and not terminated
        self.done = terminated or truncated
        reward = self._progress() - before - .01 + 5 * success - 5 * bool(self.fault)
        return self._observation(), float(reward), terminated, truncated, self._info(success, truncated)
