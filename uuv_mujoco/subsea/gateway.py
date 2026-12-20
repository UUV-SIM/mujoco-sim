"""Live reference maneuvers on the managed pilot's one flight link.

There is no physics step, scene, viewer or firmware child in this module.
The only clock for guidance is the delivered simulation clock. Wall time is
used for the operator lease, never for advancing or reconstructing a plant.
"""
from dataclasses import dataclass
import math
import time

from .web_assets import field_reports, web_response


def _limit(value, bound):
    return max(-bound, min(bound, value))


def samples(pilot, now):
    """Require actual fresh instruments before and throughout a maneuver."""
    snapshot = pilot.guidance_sample
    packets, arrivals = snapshot or (pilot.latest, pilot.arrivals)
    vehicle = pilot.latest.get("vehicle", {})
    vehicle_at = pilot.arrivals.get("vehicle", -math.inf)
    # A callback may complete between Pilot.tick's wall stamp and this read.
    now = max(now, time.monotonic())
    if not 0 <= now - vehicle_at < .25:
        return None
    for name in ("clock", "imu", "bar30"):
        if not 0 <= now - arrivals.get(name, -math.inf) < .25:
            return None
    clock = packets["clock"]
    pressure = packets["bar30"].get("pressure_pa")
    gyro = packets["imu"].get("gyro_rad_s")
    if (type(clock.get("sim_ns")) is not int or clock["sim_ns"] < 0
            or type(clock.get("epoch")) is not int or clock["epoch"] < 0
            or not isinstance(gyro, list) or len(gyro) != 3
            or not all(type(x) in (int, float) and math.isfinite(x) for x in (*gyro, pressure))
            or pressure <= 0. or vehicle.get("manual_enabled") is not True):
        return None
    sim = clock["sim_ns"] * 1.e-9
    for name in ("imu", "bar30"):
        packet = packets[name]
        capture, arrival = packet.get("capture_s"), packet.get("arrival_s")
        if (not all(type(v) in (int, float) and math.isfinite(v) for v in (capture, arrival))
                or not 0. <= capture <= arrival <= sim + .01 or sim - capture >= .25):
            return None
    return clock, pressure, gyro


@dataclass
class Maneuver:
    name: str
    run: str
    epoch: int
    start_ns: int
    pressure: float
    lease: float
    mode: str
    elapsed: float = 0.
    reason: str = ""
    last_stamp: float = 0.
    token: int = 0
    stage: str = ""
    goal: str = ""
    success: bool | None = None
    started: float = 0.

    def demand(self, pilot, now):
        """Return FRD manual inputs. Positive heave input makes the vehicle rise."""
        observation = samples(pilot, now)
        if observation is None or now - self.lease >= 1. or pilot.run_id != self.run:
            self.reason = "Lost operator or sensor feedback"
            return None
        clock, pressure, gyro = observation
        elapsed = (clock["sim_ns"] - self.start_ns)*1.e-9
        if clock["epoch"] != self.epoch or elapsed < self.elapsed:
            self.reason = "Clock discontinuity"
            return None
        self.elapsed = elapsed
        if self.name == "reference":
            if now - self.lease >= .25:
                self.reason = "Operator heartbeat expired"
                return None
            report = pilot.latest.get("runtime", {}).get("mission", {})
            if report.get("token") == self.token:
                self.stage, self.goal = report.get("stage"), report.get("goal")
                if not report.get("active"):
                    self.success = report.get("success")
                    self.reason = report.get("reason") or ("Completed" if self.success else "Controller stopped")
                    return None
            if now - self.started > 1. and (
                    report.get("token") != self.token or now - pilot.arrivals["runtime"] > .5):
                self.reason = "No fresh controller confirmation"
                return None
            return 0., 0., .5, 0.
        if elapsed >= 6.:
            self.reason = "Completed"
            return None
        if abs(pressure - self.pressure) > 7500. or max(map(abs, gyro)) > 1.5:
            self.reason = "Motion outside the mission envelope"
            return None
        # Lease expiry and both handover boundaries produce neutral commands.
        if now - self.lease >= .25 or elapsed < .20 or elapsed >= 5.5:
            return 0., 0., .5, 0.
        ramp = min(1., (elapsed-.2)/.6, max(0., (4.6-elapsed)/.75))
        # Survey and yaw scan use a bounded feed-forward command. Pressure
        # feedback opposes depth drift. The renderer is never a control input.
        surge = .19*ramp if self.name == "survey" else 0.
        yaw = .135*ramp if self.name == "scan" else 0.
        heave = _limit((pressure - self.pressure) / 11000., .085)
        return surge, 0., .5 + heave, yaw


class MissionGateway:
    """Transfer the existing pilot between operator input and local guidance."""

    def __init__(self, review=None):
        self.reports = field_reports(review)
        self.task = None
        self.error = ""

    @property
    def busy(self):
        return self.task is not None and not self.task.reason

    def request(self, ws, path):
        return web_response(ws, path, self.reports)

    def transfer(self, pilot, msg, mode, now):
        action, stamp = msg["action"], msg["stamp"]
        if action == "mission_start":
            if self.busy or pilot.phase != "Manual" or not pilot.manual or not pilot.busy:
                return False
            observation = samples(pilot, now)
            if mode not in ("MANUAL", "STABILIZE") or observation is None:
                self.error = "Use MANUAL or STABILIZE with live IMU and pressure feedback"
                return False
            name = msg.get("mission")
            if name == "reference":
                if mode != "MANUAL" or not pilot.expected_setup:
                    self.error = "Full missions require the MANUAL flight mode and an assembled vehicle"
                    return False
                setup = pilot.expected_setup
                setup.scene_config()
                if setup.fixture == "inspection" and setup.sonar != "echo":
                    self.error = "Inspection requires ECHO"
                    return False
                pilot.mission_token += 1
            elif name not in ("survey", "scan"):
                self.error = "Select a supported maneuver"
                return False
            clock, pressure, _ = observation
            self.task = Maneuver(name, pilot.run_id, clock["epoch"], clock["sim_ns"], pressure, now, mode,
                                 last_stamp=stamp, token=pilot.mission_token, started=now)
            self.error = ""
            pilot.transfer(self.task, now)
            return True
        task = self.task
        if not self.busy or pilot.mission is not task or task.run != pilot.run_id:
            return False
        # A keepalive and a later takeover can refer to the same 20 Hz frame.
        # Console has already validated their command numbers.
        if stamp < task.last_stamp or (stamp == task.last_stamp and action != "mission_manual"):
            return False
        task.last_stamp = stamp
        if action == "mission_manual":
            task.reason = "Returned to manual"
            pilot.transfer(None, now)
            return True
        if action == "mission_keep" and mode == task.mode:
            task.lease = now
            return True
        return False

    def state(self, pilot):
        task = self.task
        if task is None or task.run != pilot.run_id:
            return dict(active=False, error=self.error)
        return dict(active=self.busy, name=task.name, elapsed_s=task.elapsed, reason=task.reason,
                    start_ns=task.start_ns, error=self.error, stage=task.stage, goal=task.goal,
                    success=task.success)

    def reset(self):
        self.task = None
        self.error = ""
