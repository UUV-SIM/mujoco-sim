"""Reference control and recording for an already running local SITL assembly."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from ..bridge.plant_link import MAX_AGE
from .mission import Mission, delivered_beams
from .record import Recorder


class _DeliveryWindow:
    """Limit counters to the current mission without resetting the sensor."""

    def __init__(self, assembly):
        self.assembly = assembly
        self.start = assembly.captures
        self.delivered = 0

    @property
    def next_sequence(self):
        return self.assembly.captures - self.start

    @property
    def pending(self):
        return (self.assembly.job,) if self.next_sequence and self.assembly.job is not None else ()


class LiveMission:
    """Select one target owner each tick. Only the runner advances the solver."""

    def __init__(self, plant, bridge, path):
        self.plant = plant
        self.link = bridge._plant_link
        self.transport = bridge._sitl_transport
        self.path = path
        self.mission = None
        self.token = 0
        self.stage = "Ready"
        self.reason = self.record_error = ""
        self.score = None
        self.elapsed = 0.
        self.record = self.writer = self.finish = None
        self.writes = []
        self.plant.measurements = {}
        self.sample_period = max(1, round(.02 / plant.config.dt))
        self.manual = SimpleNamespace(plant=plant, phase="Manual", dvl=None)
        sensors = bridge.native_sensors
        sensors.live = self
        self.assembly = sensors._assembly
        self.assembly.on_delivery = self.deliver

    def deliver(self, ping, stamp):
        """Consume exactly the frame released to the GUI, with its frozen pose."""
        m = self.mission
        if m and ping.frame.capture_s >= m.start_time:
            m.survey.accept(ping)
            m.echo.delivered += 1
        if self.record:
            self.writes.append(self.writer.submit(self.record.ping, ping, stamp))

    def status(self):
        p, m = self.plant, self.mission
        finished = self.finish is not None and self.finish.done()
        error = self.record_error
        if finished and self.finish.exception() is not None:
            error = str(self.finish.exception()) or "Recording writer failed"
        return dict(token=self.token, active=m is not None, stage=m.phase if m else self.stage,
                    elapsed=self.elapsed, goal=m.goal.tolist() if m else [], reason=self.reason,
                    success=self.score["pass"] if self.score else None, score=self.score,
                    observation=m.survey.observation(p.data.time) if m else {},
                    pwm=[round(1500 + 400*p.runtime.thr_target[k]) for k in p.channels] if m else [],
                    recording=self.record is not None, record_error=error,
                    saving=self.finish is not None and not finished, saved=finished and not error)

    def _interlock(self, now):
        link, runtime = self.link, self.plant.runtime
        if not 0 <= now - link.mission_stamp < .25:
            return "Control lease expired"
        if not (link.armed and self.transport._sitl_vehicle_armed and 0 <= now - link.last <= MAX_AGE):
            return "SITL disarmed or heartbeat lost"
        if link.mode != 19 or self.transport._sitl_vehicle_mode != "MANUAL":
            return "SITL MANUAL required"
        if not 0 <= now - runtime.sitl_servo_runtime.last_wall["value"] < min(.25, runtime.sitl_servo_timeout_s):
            return "SITL servo stream expired"
        if link.mission_token <= link.retired_token:
            return "Control released"
        return ""

    def _stop(self, reason):
        self.link.retire()
        self.link.reference = False
        self.stage = "Stopped"
        if self.score:
            self.stage = "Completed" if self.score["pass"] else "Failed"
        self.reason = reason
        self.plant.stop()
        self.mission = None

    def before_step(self, now):
        """Return true when reference targets replace the manual servo targets."""
        link, p = self.link, self.plant
        if link.recording != (self.record is not None):
            self._recording(link.recording)
        if not self.mission and link.mission_token <= self.token:
            return False
        reason = self._interlock(now)
        if self.token != link.mission_token:
            self.token = link.mission_token
            self.score = None
            self.elapsed = 0.
            if self.mission:
                reason = "Concurrent start refused"
        if reason:
            self._stop(reason)
            return False
        try:
            if not self.mission:
                self.reason = ""
                stream = _DeliveryWindow(self.assembly)
                self.mission = Mission(p, delivered=stream)
                p.enable()
                link.reference = True
            if self.mission.steps % self.mission.interval == 0:
                self.mission.before_control()
                p._set_targets()
        except (ValueError, RuntimeError) as error:
            self._stop(str(error))
            return False
        return True

    def after_step(self):
        p, m = self.plant, self.mission
        if m:
            self.elapsed = float(p.data.time) - m.start_time
            try:
                m._score_contact()
                if m.steps % m.interval == 0 or m.steps >= m.goal_steps:
                    m.after_control()
                    if m.done:
                        self.score = m.result()
                        self._stop("Passed" if self.score["pass"] else _failure(self.score))
            except (ValueError, RuntimeError) as error:
                self._stop(str(error))
        if self.record and (not self.record.rows or p.tick % self.sample_period == 0):
            if not m:
                p.enabled = self.transport._sitl_vehicle_armed
                self.manual.dvl = delivered_beams(p)
            self.record.sample(m or self.manual)

    def _recording(self, requested):
        if requested:
            if self.writer is not None or self.record_error:
                return
            try:
                if not self.path:
                    raise ValueError("No recording destination configured")
                self.record = Recorder(self.path, save_echo=True)
                self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="record")
            except (OSError, ValueError) as error:
                self.record_error = str(error)
        elif self.record:
            result = dict(self.score or {}, runtime=self.plant.identity, mission=self.status())
            record, self.record = self.record, None
            self.finish = self.writer.submit(self._save, record, result)

    def _save(self, record, result):
        try:
            for write in self.writes:
                write.result()
            record.finish(result)
        except (OSError, ValueError, RuntimeError, TypeError) as error:
            self.record_error = str(error)

    def close(self):
        if self.mission:
            self._stop("Simulator stopped")
        self._recording(False)
        if self.writer:
            self.writer.shutdown()


def _failure(score):
    if score["hull_contact_samples"]:
        return "Hull or tool collision"
    if score.get("coverage") is not None and score["coverage"] < .9:
        return "Insufficient acoustic coverage"
    if score.get("misses") or score.get("false_positive"):
        return "Anomaly detections did not match the inspection"
    if score.get("median_standoff_error_m", 0.) is None or score.get("median_standoff_error_m", 0.) >= .25:
        return "Structure tracking error"
    if score["task"] == "lift":
        return "Sample hold or release outside tolerance"
    if score["task"] in ("valve", "inspection"):
        return "Valve grasp, turn, hold or retreat outside tolerance"
    return "Survey endpoint or observed cell count outside tolerance"
