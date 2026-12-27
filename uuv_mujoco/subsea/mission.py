"""Deterministic reference missions sharing the same plant, tracker and evaluator."""
from __future__ import annotations

import math

import numpy as np

from .arm import tool_reach
from .control import LOOKAHEAD_M, hold
from .echo import EchoConfig
from .pipeline import VALVE
from .plant import Plant
from .survey import EchoClock, Survey


def _dvl_at(plant, now):
    sample = plant.measurements.get("dvl") if plant.config.dvl else None
    if sample:
        capture = sample["capture_s"]
        arrival = sample.get("arrival_s", capture)
        if capture <= arrival <= sample.get("delivered_s", arrival) <= now + 1.e-9:
            return sample
    return None


def delivered_beams(plant):
    """Adapt the latest delivered A50 packet to the version-one trace fields."""
    sample = _dvl_at(plant, plant.data.time)
    if sample is None:
        return None
    if "beam_ranges_m" not in sample:
        return (None,) * 4, (0.,) * 4, ("unavailable",) * 4
    ranges = sample["beam_ranges_m"]
    # The manifest retains the precise dropout reason for each transducer.
    reasons = tuple("ok" if r is not None else "no_return" for r in ranges)
    return tuple(ranges), tuple(sample["beam_incidence"]), reasons


class Mission:
    """Step a reference controller. No joint teleports, contact attachment or external I/O."""

    def __init__(self, plant: Plant, profile: EchoConfig | None = None, *, epoch=0, grip=True, delivered=None):
        self.plant = p = plant
        cfg = p.config
        self.start_tick = p.tick
        self.start_time = float(p.data.time)
        self.task = cfg.fixture
        self.grip = grip
        self.survey = Survey(cfg.world)
        from ..bridge.assembly_observations import ECHO_MIN_DELAY
        self.surface_at = getattr(p, "surface_at", None)
        self.delivered = delivered
        self.echo = delivered if cfg.sonar else None
        self._echo_observer = None
        if profile is not None:
            if delivered is not None:
                raise ValueError("Choose a single imaging clock")
            self.echo = EchoClock(p.model, profile, epoch, surface_at=self.surface_at,
                                  min_delay_s=ECHO_MIN_DELAY if cfg.live_instruments else 0.)
            # Session clocks can start at a nonzero epoch. Bind before any capture.
            if any(m.kind == "echo" and m.role == "primary" for m in cfg.sensor_mounts):
                self._echo_observer = getattr(p, "observer", None)
                if self._echo_observer is not None:
                    self._echo_observer.bind_echo_clock(self.echo)
        if self.echo and not cfg.sonar:
            raise ValueError("The active vehicle has no sonar mount")
        if cfg.fixture == "inspection" and not self.echo:
            raise ValueError("Inspection requires an active imaging sonar profile")
        self.interval = max(1, round(.02/cfg.dt))
        if profile is not None and self.interval*cfg.dt*profile.hz > 1.:
            self.interval = max(1, int(1./(cfg.dt*profile.hz)))
        self.speed = .68
        self.start_x = float(p.position[0])
        self.end_x = float(p.model.site("mission_goal").pos[0]) if cfg.world != "pool" else 1.
        if self.task in ("survey", "inspection") and self.start_x >= self.end_x:
            raise ValueError("Move behind the survey goal before starting")
        self.brake_s = min(2., (self.end_x-self.start_x)/self.speed)
        self.brake_start_s = (self.end_x-self.start_x)/self.speed - self.brake_s/2
        self.settle_s = 1.5
        self.survey_s = self.brake_start_s + self.brake_s + self.settle_s
        self.work_x = VALVE[0] - tool_reach("arm")
        self.valve_s = self.survey_s+2.8 if self.task == "inspection" else .0
        self.duration = {"survey": self.survey_s, "lift": 10.5, "valve": 11.,
                         "inspection": self.valve_s+11.}[self.task]
        self.goal_steps = round(self.duration / cfg.dt)
        self.peak_contact = 0.
        self.peak_force = 0.
        self.both = 0
        self.hull_hits = 0
        self._vehicle = {p.model.geom(i).name for i, body in enumerate(p.model.geom_bodyid)
                         if p.model.body_rootid[body] == p.base}
        self._grasp_surface = {"valve": "valve_handle", "inspection": "valve_handle",
                               "lift": "test_bar_grip"}.get(self.task)
        self.hold_s = 0.
        self.best_hold_s = 0.
        self.max_lift = 0.
        self.max_angle = 0.
        self.post_release_error = 0.
        self.dvl_total = self.dvl_lost = 0
        self.last_dvl_seq = -1
        self.saturated = self.track_lost = self.contact_events = 0
        self._touching = False
        self.peak_wrist_slip = self.peak_base_error = self.peak_torque = 0.
        self.corridor = []
        self.goal = np.zeros(3)
        self.peak_hull_contact = 0.
        self.phase = "Ready"
        self.done = False

    @property
    def dvl(self):
        return delivered_beams(self.plant)

    def _scan(self, now, record, *, manual=False):
        p = self.plant
        sample = _dvl_at(p, now)
        if sample and sample["seq"] > self.last_dvl_seq and sample["capture_s"] >= self.start_time:
            self.last_dvl_seq = sample["seq"]
            self.dvl_total += 1
            self.dvl_lost += int(not sample["valid"])
        if self.echo and self.delivered is None:
            for ping in self.echo.update(p.data, capture=manual or self.steps < self.goal_steps):
                if self._echo_observer is not None:
                    self._echo_observer.deliver_echo(ping.frame, now)
                self.survey.accept(ping)
                if record:
                    record.ping(ping, now, self.survey)

    def _reference(self, now):
        cfg = self.plant.config
        if self.task == "lift":
            # Return the loose sample to its pedestal before opening. A free
            # fall from the hold height can tip a slender specimen on impact.
            lift = np.clip((now-2.2)/.8, 0., 1.)
            lower = np.clip((now-6.95)/1.45, 0., 1.)
            raise_by = .19 * lift - .184 * (.5 - .5*math.cos(math.pi*lower))
            self.phase = ("Close" if now < 2.2 else "Lift" if now < 3.7
                          else "Hold" if now < 6.95 else "Lower" if now < 8.55 else "Release")
            pwm = 1100 if self.grip and now < 8.55 else 1900
            return (0., 0., -3.2 + raise_by), 0., 0., pwm
        if self.task == "survey" or now < self.valve_s:
            if self.task == "inspection" and now >= self.survey_s:
                self.phase = "Approach"
                return (min(self.work_x, self.end_x + (now-self.survey_s)*.18), 0., -3.2), 0., 0., 1900
            self.phase = "Track" if cfg.world in ("pipeline", "farm") else "Survey"
            x = min(self.end_x, self.start_x+self.speed*now)
            speed = self.speed
            if now >= self.brake_start_s:
                # Stop smoothly so a long AUV does not coast into the valve.
                left = max(0., self.brake_start_s + self.brake_s - now)
                speed = self.speed * left/self.brake_s
                x = self.end_x - .5 * speed * left
            y = self.survey.lateral_target if self.start_time+now-self.survey.last_seen < .5 else 0.
            if cfg.vehicle == "scout":
                # Finish the transition one lookahead before braking to let the hull turn.
                y *= self._line_weight(now)
            elif self.end_x-x < 1.2:
                y *= max(0., (self.end_x-x)/1.2)
            return (x, y, -3.2), speed, 0., 1900
        t = now-self.valve_s
        self.phase = ("Close" if t < 2.1 else "Turn" if t < 5.9
                      else "Release" if t < 7.6 else "Retreat")
        roll = np.clip((t-2.1)/2.7, 0., 1.) * math.pi/2
        pwm = 1100 if self.grip and t < 6. else 1900
        return (self.work_x-np.clip((t-7.6)*.45, 0., .78), 0., -3.2), 0., roll, pwm

    def _line_weight(self, now):
        distance = (self.brake_start_s - now) * self.speed
        return np.clip((distance - LOOKAHEAD_M)/(2*LOOKAHEAD_M), 0., 1.)

    @property
    def steps(self):
        return self.plant.tick - self.start_tick

    def advance(self, record=None):
        if self.done:
            return
        self.before_control(record)
        self.plant.step(min(self.interval, self.goal_steps-self.steps), after_step=self._score_contact)
        self.after_control(record)

    def before_control(self, record=None):
        """Issue one reference update without advancing the solver."""
        p = self.plant
        if self.done:
            return
        if not p.enabled:
            raise RuntimeError("Enable the local simulation before advancing the mission")
        now = float(p.data.time)
        self._scan(now, record)
        goal, speed, roll, pwm = self._reference(now - self.start_time)
        self.goal[:] = goal
        if p.arm.jaws:
            p.arm.command([0., 0., 0., roll] if p.arm.joints else None, pwm)
        if self.task == "survey" and p.config.vehicle == "scout":
            # Anticipate sideways drift with diminishing steering authority.
            # The mean speed during the linear braking ramp is half cruise.
            coast = self.settle_s + self.brake_s / 2
            remaining = max(0., coast - max(0., now - self.brake_start_s))
            hold(p, goal, speed, cruise_speed=self.speed,
                 drift_s=remaining * (1. - self._line_weight(now)))
        else:
            hold(p, goal, speed)
        if record:
            record.sample(self)

    def after_control(self, record=None):
        """Score a completed control interval after its final contact sample."""
        p = self.plant
        self._score_step()
        if self.steps >= self.goal_steps:
            self._scan(p.data.time, record)
            self.done = True
            self.phase = "Stopped"
            p.stop()
            if record:
                record.sample(self)

    def _score_step(self):
        p, d = self.plant, self.plant.data
        self.peak_force = max(self.peak_force, float(np.abs(d.ctrl[p.indices]).max()))
        self.saturated += int(np.any(np.abs(p.demand) >= p.scene.hull.max_force - 1e-6))
        err = float(np.linalg.norm(p.position - self.goal))
        self.peak_base_error = max(self.peak_base_error, err)
        if self.phase == "Track" and self.echo:
            # Truth scoring is deferred until all the commands have been issued.
            self.corridor.append(p.position[:2].copy())
            self.track_lost += int(d.time - self.survey.last_seen > .5)

    def _score_contact(self):
        """Check all links at solver rate, including contacts shorter than a control tick."""
        p = self.plant
        d, interval = p.data, p.config.dt
        fingers = set()
        net = 0.
        collision = False
        for a, b, force in p.contacts():
            if (a in self._vehicle) == (b in self._vehicle):
                continue
            source, target = (a, b) if a in self._vehicle else (b, a)
            if source.startswith("jaw_") and target == self._grasp_surface:
                fingers.add(source.split("_", 2)[1])
                net += force
            else:
                collision = True
                self.peak_hull_contact = max(self.peak_hull_contact, force)
        self.hull_hits += int(collision)
        self.peak_contact = max(net, self.peak_contact)
        if net > 500.:
            raise RuntimeError("Implausible Newton jaw force, inspect drive and contact settings")
        self.both += int(len(fingers) == 2)
        if len(fingers) == 2 and not self._touching:
            self.contact_events += 1
        self._touching = len(fingers) == 2
        if self.task == "lift":
            height = float(d.joint("test_bar_free").qpos[2] - p.model.body("test_bar").pos[2])
            self.max_lift = max(self.max_lift, height)
            self.hold_s = self.hold_s+interval if height >= .1 and len(fingers)==2 else 0.
            self.best_hold_s = max(self.best_hold_s, self.hold_s)
        elif self.task in ("valve", "inspection"):
            angle = float(np.rad2deg(d.joint("valve").qpos[0]))
            self.max_angle = max(self.max_angle, angle)
            self.peak_torque = max(self.peak_torque, abs(float(d.joint("valve").qfrc_constraint[0])))
            if self._touching and self.phase == "Turn":
                roll = float(np.rad2deg(d.joint("arm_roll").qpos[0]))
                self.peak_wrist_slip = max(self.peak_wrist_slip, abs(roll-angle))
            if d.time-self.start_time-self.valve_s >= 7.6-1e-8:
                self.post_release_error = max(self.post_release_error, abs(angle-90.))
                self.hold_s = self.hold_s+interval if abs(angle-90.) <= 5. and not fingers else 0.
                self.best_hold_s = max(self.best_hold_s, self.hold_s)

    def _truth_clearance(self):
        """Check actual centerline standoff after the controller has stopped."""
        if not self.corridor:
            return None
        m = self.plant.model
        x, y = np.asarray(self.corridor).T
        if self.plant.config.world == "farm":
            panels = [m.geom(i) for i in range(m.ngeom) if m.geom(i).name.startswith("net_j_")]
            centers = np.stack([g.pos for g in panels])
            at = np.argmin(np.abs(x[:, None] - centers[:, 0]), axis=1)
            slope = np.array([np.tan(2*np.arctan2(g.quat[3], g.quat[0])) for g in panels])
            axis = centers[at, 1] + slope[at] * (x - centers[at, 0])
        else:
            axis = float(m.geom("pipe_main").pos[1])
        return float(np.median(np.abs(axis - y - 1.5)))

    def result(self):
        p, d = self.plant, self.plant.data
        result = {"config": p.config.wire(), "scene_sha256": p.scene.digest, "steps": self.steps,
                  "time_s": float(d.time)-self.start_time, "finished": self.done, "task": self.task,
                  "contact_sample_dt_s": p.config.dt, "feedback": "simulated_state",
                  "peak_thruster_n": self.peak_force, "peak_sum_jaw_normal_n": self.peak_contact,
                  "both_jaws_contact_samples": self.both, "hull_contact_samples": self.hull_hits,
                  "peak_hull_contact_n": self.peak_hull_contact, "saturated_samples": self.saturated,
                  "grasp_events": self.contact_events, "peak_base_error_m": self.peak_base_error,
                  "position_m": p.position.tolist(), "dvl_samples": self.dvl_total,
                  "dvl_loss_samples": self.dvl_lost, "pass": self.done and self.hull_hits == 0}
        if self.echo:
            result.update(echo_captures=self.echo.next_sequence, echo_delivered=self.echo.delivered,
                          echo_in_flight=len(self.echo.pending))
        if self.task in ("survey", "inspection"):
            truth = []
            if p.config.world == "pipeline":
                truth = [p.model.geom(f"defect_{i}").pos[0] for i in range(3)]
            if not self.echo:
                result.update(evaluation="transit", coverage=None)
            elif p.config.world in ("pipeline", "farm"):
                result.update(evaluation="structure_tracking", **self.survey.score(truth))
                result["median_measured_surface_error_m"] = result["median_standoff_error_m"]
                result["median_standoff_error_m"] = err = self._truth_clearance()
                result["lost_control_samples"] = self.track_lost
                result["pass"] &= result["coverage"] >= .90 and err is not None and err < .25
                if self.task == "inspection":
                    result["pass"] &= result["misses"] == 0 and result["false_positive"] == 0
            else:
                result.update(evaluation="acoustic_transect",
                              coverage=self.survey.coverage, observed_cells=len(self.survey.cells))
                result["pass"] &= result["coverage"] >= .90 and result["observed_cells"] >= 8
            if self.task == "survey":
                result["goal_error_m"] = float(np.linalg.norm(p.position-[self.end_x, 0., -3.2]))
                result["pass"] &= result["goal_error_m"] < .25
        if self.task == "lift":
            final = float(d.joint("test_bar_free").qpos[2] - p.model.body("test_bar").pos[2])
            result.update(max_lift_m=self.max_lift, hold_s=self.best_hold_s, final_height_m=final)
            result["pass"] &= self.best_hold_s >= 3. and abs(final) < .02
        if self.task in ("valve", "inspection"):
            result.update(angle_deg=float(np.rad2deg(d.joint("valve").qpos[0])),
                          peak_angle_deg=self.max_angle, released_hold_s=self.best_hold_s,
                          peak_net_constraint_torque_nm=self.peak_torque,
                          peak_wrist_shaft_difference_deg=self.peak_wrist_slip,
                          post_release_error_deg=self.post_release_error,
                          retreat_m=float(self.work_x-p.position[0]))
            result["pass"] &= (self.both > 0 and self.best_hold_s >= 2.
                               and self.post_release_error <= 5. and result["retreat_m"] >= .5)
        result["pass"] = bool(result["pass"])
        return result

    def run(self, record=None):
        self.plant.enable()
        try:
            while not self.done:
                self.advance(record)
            return self.result()
        finally:
            self.plant.stop()
