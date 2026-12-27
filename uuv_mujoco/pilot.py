"""Local, disarmed-by-default BlueROV2 motion checks and rendering telemetry.

Only managed, private SITL sessions created here can receive these commands.
The renderer never feeds joint or pose data back to navigation or sensors.
"""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import queue
import time
from uuid import uuid4
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from .bridge.plant_link import split_frame
from .physics.engines import DEFAULT_ENGINE
from .physics.thruster_mapping import BLUEROV2_SERVO_MAP
from .sitl import simulation
from .station_setup import DEFAULT_PROFILE
from .station_sensors import matches_sample, streams

ROOT = "uuv/bluerov2/"
SCENE = Path(__file__).parent / "scenes/bluerov2_research_pool_scene.xml"
NEUTRAL = (0., 0., .5, 0.)
# Name, FRD pilot axis, sign and duration. Pitch is passive on VECTORED.
MOVES = {
    "Forward": (0, 1, 1.55), "Reverse": (0, -1, 1.55),
    "Right": (1, 1, 1.55), "Left": (1, -1, 1.55),
    "Up": (2, 1, 1.35), "Down": (2, -1, 1.35),
    "Yaw R": (3, 1, 1.30), "Yaw L": (3, -1, 1.30),
    "Roll R": (4, 1, 1.15), "Roll L": (4, -1, 1.15),
}


def _command(name):
    values = [*NEUTRAL, 0.]
    if name:
        axis, direction, _ = MOVES[name]
        values[axis] += direction * (.46, .46, .17, .37, .21)[axis]
    return values


def _rotation(frame):
    return Rotation.from_quat(frame[[6, 7, 8, 5]])


def score(name, frames, readings, motor_outputs):
    """Compare independent visual displacement and modeled sensor response."""
    axis, sign, _ = MOVES[name]
    a, b = frames[0], frames[-1]
    initial = _rotation(a)
    delta = initial.inv().apply(b[2:5] - a[2:5])
    angles = (initial.inv() * _rotation(b)).as_rotvec(degrees=True)
    change = float((delta[0], -delta[1], delta[2], -angles[2], angles[0])[axis])
    sensor = float(np.median(readings[len(readings)//3:])) if readings else None
    threshold = .05 if axis < 3 else 3.
    peak = np.max(np.abs(np.asarray(frames)[:, -6:]), axis=0)
    pwm = np.max(np.abs(np.asarray(motor_outputs) - 1500), axis=0) if motor_outputs else np.zeros(6)
    contacts = max(int(f[1]) for f in frames)
    active = slice(4, 6) if axis in (2, 4) else slice(0, 4)
    duration = float(b[0] - a[0])
    ok = bool(change*sign > threshold and sensor is not None and sensor*sign > .02
              and len(readings) >= 5 and abs(duration - MOVES[name][2]) <= .20
              and np.min(peak[active]) > .25 and np.min(pwm[active]) > 25 and contacts == 0)
    return dict(motion=name, passed=ok, delta=round(change, 4),
                unit="m" if axis < 3 else "deg", duration_s=round(duration, 3),
                sensor_median=None if sensor is None else round(sensor, 4),
                sensor="DVL m/s" if axis < 3 else "IMU rad/s", samples=len(readings),
                contacts=contacts, peak_n=np.round(peak, 3).tolist(), pwm_delta_us=pwm.tolist())


class _ArmDenied(RuntimeError):
    """An explicit rejection by the managed autopilot, distinct from a lost ACK."""


def _set_armed(sub, armed):
    """Request a normal state transition from the managed SITL, checking its ACK."""
    from mavsdk.plugins.mavlink_direct import MavlinkMessage
    if not getattr(sub, "_plant_socket", None):
        raise RuntimeError("A private simulation is required")
    fields = dict(command=400, param1=int(armed), target_system=sub._sysid, target_component=1)
    message = MavlinkMessage(message_name="COMMAND_LONG", target_system_id=sub._sysid,
                             target_component_id=1, fields_json=json.dumps(fields))
    reply = sub._direct.send_command(message)
    ack = json.loads(reply.fields_json)
    if (reply.message_name != "COMMAND_ACK" or reply.system_id != sub._sysid
            or reply.component_id != 1 or ack.get("command") != 400):
        raise RuntimeError(f"Invalid SITL transition acknowledgement: {ack}")
    result = ack.get("result")
    if armed and type(result) is int and result in (1, 2):
        reason = "temporarily rejected" if result == 1 else "denied"
        raise _ArmDenied(f"ArduSub {reason} arming (MAV_RESULT {result}). Check the SITL pre-arm messages.")
    if type(result) is not int or result != 0:
        raise RuntimeError(f"SITL rejected transition: {ack}")


@dataclass
class Options:
    """Isolated local process ports, engine and scenario for the interactive bench."""
    engine: str = DEFAULT_ENGINE
    profile: str | None = DEFAULT_PROFILE
    instance: int = 74
    zenoh_port: int = 7549
    sdk_port: int = 14641
    sim_port: int = 9104
    report: Path | None = None
    device: str = "cpu"
    cuda_graph: bool | None = None
    record_path: Path | None = None


@contextmanager
def bench(options):
    """Own the lifetime of one local simulator and its pilot."""
    from .station_setup import Setup
    setup = Setup()
    profile = setup.resolve_profile(options.profile, options.engine, options.device)
    with _session(replace(options, profile=profile), setup) as pilot:
        yield pilot


@contextmanager
def _session(options, setup=None):
    from .station_setup import supports_assembly
    if not supports_assembly(options.engine, options.device):
        raise ValueError("Use Newton SolverMuJoCo on CPU or CUDA")
    if setup is not None and setup.direct_force_dt not in (None, .0005):
        raise ValueError("Live SITL requires --dt 0.0005")
    import zenoh
    from .physics.engines import _use_cuda_graph

    graph = _use_cuda_graph(options.engine, options.device, options.cuda_graph)
    args = ["--headless", "--scene", str(SCENE), "--vehicle", "bluerov2_standard",
            "--engine", options.engine, "--profile", options.profile,
            "--device", options.device, "--cuda-graph" if graph else "--no-cuda-graph",
            "--zenoh", "--zenoh-manual", "--zenoh-port", str(options.zenoh_port),
            "--sitl-instance", str(options.instance), "--render-frames"]
    if setup is not None:
        args.extend(["--station-loadout", json.dumps(setup.wire())])
    cfg = zenoh.Config()
    cfg.insert_json5("mode", '"client"')
    cfg.insert_json5("connect/endpoints", json.dumps([f"tcp/127.0.0.1:{options.zenoh_port}"]))
    cfg.insert_json5("scouting/multicast/enabled", "false")
    with simulation(sdk_port=options.sdk_port,
                    sim_port=options.sim_port, sim_args=args, record_path=options.record_path) as (sub, process), zenoh.open(cfg) as link:
        pilot = Pilot(sub, process, link, options)
        pilot.expected_setup = setup
        if setup is not None:
            pilot.mount_streams = streams(setup.sensor_mounts)
        with link.declare_subscriber(ROOT+"*", pilot.receive):
            try:
                yield pilot
            finally:
                if pilot.busy:
                    pilot.stop()


class Pilot:
    """Run bounded manual pulses, sampling evidence separately from control."""

    def __init__(self, sub, process, link, options):
        self.sub, self.process, self.link, self.options = sub, process, link, options
        self.propulsion_names: tuple[str, ...] = BLUEROV2_SERVO_MAP
        self.actuator_names = tuple(a.attrib["name"] for a in ElementTree.parse(SCENE).findall("actuator/*"))
        self.events = queue.SimpleQueue()
        self.latest, self.arrivals = {}, {}
        self.mount_streams = {}
        self._mount_generation = -1
        self._photo_listeners = ()
        self._photo_receipts = {}
        self.mount_snapshot = {}
        self.guidance_sample = None
        self.lost = {}
        self.expected_setup = self.scene_digest = self.frame_length = None
        # A managed station passes the same directory name to its runner as UUV_RUN_ID.
        # Standalone benches without a recording path have no negotiated run identifier.
        self._managed_run = options is not None and options.record_path is not None
        self.run_id = options.record_path.name if self._managed_run else uuid4().hex[:16]
        self.last_report = None
        self.command_hash = hashlib.sha256()
        self.imu_queue = deque(maxlen=20)
        self.seq = 0
        self.frame = self.velocity = None
        self.integration_steps = self.solver_contact_steps = self.max_contacts = None
        self.last_frame = 0.
        self.phase = "Warmup"
        self.current = None
        self.until = time.monotonic() + 8
        self.pending = deque()
        self.results = []
        self.full = False
        self.last_send = 0.
        self.arm_error = ""
        self.status = "Waiting for ArduSub"
        self.busy = False
        self.done = False
        self.peak_pitch = 0.
        self.manual = False
        self.mission = None
        self.recording = False
        self._lease_retry = False
        self.mission_token = 0
        self.last_lease = 0.
        self.sticks = NEUTRAL
        self.last_input = self.last_activity = 0.
        self._last_sample = -1
        self._last_sensor = -1

    def receive(self, sample):
        """Store incoming measurement and status packets by topic."""
        key = str(sample.key_expr).removeprefix(ROOT)
        mount = self.mount_streams.get(key)
        if mount or key in ("clock", "battery", "dvl", "bar30", "imu", "ping360", "vehicle", "tool", "echo", "runtime"):
            try:
                row = json.loads(sample.payload.to_bytes())
            except (ValueError, RecursionError):
                return
            seq = row.get("seq") if isinstance(row, dict) else None
            if type(seq) is not int or not 0 <= seq < 2**63:
                return
            if self._managed_run and (key == "runtime" or "run" in row) and row.get("run") != self.run_id:
                return
            clock = self.latest.get("clock", {})
            epoch = clock.get("epoch")
            previous = self.latest.get(key, {}).get("seq")
            if previous is not None and seq <= previous:
                return
            if mount:
                if (not matches_sample(mount, row) or row["epoch"] != epoch
                        or row["generation"] < self._mount_generation):
                    return
                last = self.latest.get(key)
                if (last and last["generation"] == row["generation"]
                        and (row["capture_s"] <= last["capture_s"] or row["delivered_s"] < last["delivered_s"])):
                    return
                if row["generation"] != self._mount_generation:
                    self._mount_generation = row["generation"]
                    self._photo_receipts.clear()
                    self.mount_snapshot.clear()
                    for stream in self.mount_streams:
                        self.arrivals.pop(stream, None)
            if key == "clock" and epoch is not None and row.get("epoch") != epoch:
                self.mount_snapshot.clear()
                self.arrivals.clear()
                self.imu_queue.clear()
            if key == "echo" and epoch is not None and row.get("epoch") != epoch:
                return
            if previous is not None:
                self.lost[key] = self.lost.get(key, 0) + seq - previous - 1
            reset = False
            if key == "clock":
                before, after = clock.get("sim_ns"), row.get("sim_ns")
                rewind = type(before) is int and type(after) is int and after < before
                reset = epoch != row.get("epoch") or rewind
                if reset:
                    self._photo_receipts.clear()
            received = time.monotonic()
            if mount and mount.camera_mode != "light":
                # Only latest and the clock-aligned snapshot can be displayed.
                # Keep their original packet references, never a topic-wide age.
                snapshot = self.mount_snapshot.get(key)
                prior = self._photo_receipts.get(key, ())
                held = tuple(pair for pair in prior if pair[0] is snapshot)
                self._photo_receipts[key] = ((row, received), *held)
            self.latest[key] = row
            self.arrivals[key] = received
            if key == "clock":
                # Publish one coherent sensor snapshot. Zenoh may dispatch the next
                # IMU packet before the corresponding simulation clock arrives.
                keys = ("clock", "imu", "bar30")
                self.guidance_sample = (
                    {k: self.latest.get(k, {}) for k in keys},
                    ({k: self.arrivals[k] for k in keys if k in self.arrivals}
                     if self.mount_streams else self.arrivals.copy()),
                )
                if self.mount_streams and type(row.get("sim_ns")) is int:
                    now = row["sim_ns"] * 1.e-9 + 1.e-9
                    for stream in self.mount_streams:
                        packet = self.latest.get(stream)
                        if packet and stream in self.arrivals and packet["delivered_s"] <= now:
                            self.mount_snapshot[stream] = packet
            if key == "imu":
                self.imu_queue.append(row)
            if self._photo_listeners and (key == "clock" or (mount and mount.kind == "camera")):
                for wake in self._photo_listeners:
                    wake(reset)

    def fresh(self, key):
        """Return whether a packet has arrived within the topic's time limit."""
        limit = 2.5 if key in ("battery", "runtime") else 1.
        mount = self.mount_streams.get(key)
        if ((key == "echo" or mount and mount.kind == "echo")
                and self.expected_setup and self.expected_setup.sonar == "echo"):
            limit = max(limit, 2. / self.expected_setup.echo_hz)
        return key in self.arrivals and time.monotonic() - self.arrivals[key] < limit

    def steer(self, axes, stamp):
        """Accept only fresh, ordered sticks belonging to the armed simulation."""
        now = time.monotonic()
        if not (self.manual and self.phase == "Manual" and self.last_input < stamp <= now
                and now - stamp < .25 and isinstance(axes, (list, tuple)) and len(axes) == 4
                and all(type(v) in (float, int) and -1 <= v <= 1 for v in axes)):
            return False
        x, y, up, yaw = axes
        # Keep the same full-scale inputs as the directional tests.
        self.sticks = (.46*x, .46*y, .5 + .17*up, .37*yaw)
        self.last_input = stamp
        if self.sticks != NEUTRAL:
            self.last_activity = now
        return True

    def _send(self, name=None, axes=None):
        self.seq += 1
        x, y, z, r, roll = _command(name) if axes is None else (*axes, 0.)
        row = dict(seq=self.seq, monotonic_s=time.monotonic(), x=x, y=y, z=z, r=r)
        if self.full:
            self.command_hash.update(json.dumps([x, y, z, r, roll], allow_nan=False).encode())
        if roll:
            row["roll"] = roll
        self.link.put(ROOT+"cmd/manual", json.dumps(row).encode())
        self.last_send = time.monotonic()

    def _read_frame(self):
        while True:
            try:
                frame, state = split_frame(np.frombuffer(self.sub._plant_socket.recv(65536), dtype="<f8"))
            except BlockingIOError:
                return
            if (len(frame) < 2 + 7 + len(self.actuator_names) or not np.isfinite(frame).all() or frame[0] < 0
                    or (getattr(self, "frame_length", None) is not None and len(frame) != self.frame_length)):
                raise RuntimeError("Invalid local render frame")
            # An old or replayed pose must not keep the control gate open.
            if getattr(self, "frame", None) is not None and frame[0] <= self.frame[0]:
                continue
            if state is not None:
                if self.integration_steps is not None and state[0] <= self.integration_steps:
                    raise RuntimeError("Non-monotonic physics counter")
                self.integration_steps, self.solver_contact_steps, self.max_contacts, self.velocity = state
            elif getattr(self, "integration_steps", None) is not None:
                raise RuntimeError("Missing local state counters")
            self.frame = frame
            self.last_frame = time.monotonic()

    def _hull_axes(self, kind, vector):
        """Express a primary IMU (FLU) or DVL (FRD) reading in hull axes."""
        for mount in getattr(self.expected_setup, "sensor_mounts", ()):
            if mount.kind == kind and mount.role == "primary":
                w, x, y, z = mount.quaternion_wxyz
                turned = Rotation.from_quat((x, y, z, w)).apply(vector)
                return turned * (1, -1, -1) if kind == "dvl" else turned
        return vector

    def _sample(self):
        if self.frame is None or self.current is None or self.frame[0] == self._last_sample:
            return
        self._last_sample = self.frame[0]
        self.frames.append(self.frame)
        self.peak_pitch = max(self.peak_pitch, abs(_rotation(self.frame).as_euler("xyz", degrees=True)[1]))
        axis = MOVES[self.current][0]
        name = "dvl" if axis < 3 else "imu"
        packet = self.latest.get(name, {})
        if self.fresh(name) and packet.get("seq") != self._last_sensor:
            self._last_sensor = packet["seq"]
            if axis < 3 and packet.get("valid"):
                velocity = self._hull_axes("dvl", packet["velocity_frd_m_s"])
                self.readings.append(velocity[axis] * (-1 if axis == 2 else 1))
            elif axis >= 3:
                gyro = self._hull_axes("imu", packet["gyro_rad_s"])
                self.readings.append(-gyro[2] if axis == 3 else gyro[0])
        try:
            output = self.sub.read("SERVO_OUTPUT_RAW", timeout=0, max_age=.6)
            self.motors.append([output[f"servo{i}_raw"] for i in range(1, 7)])
        except TimeoutError:
            pass

    def publish_lease(self, active):
        """Keep recording independent of the pilot source and revoke guidance on handover."""
        from .bridge.plant_link import MISSION_PACKET
        now = time.monotonic()
        try:
            self.sub._plant_socket.send(MISSION_PACKET.pack(
                b"MISS", now, self.mission_token, active, self.recording))
            self._lease_retry = False
            self.last_lease = now
            return True
        except BlockingIOError:
            self._lease_retry = True
            self.last_lease = 0.
            return False

    def transfer(self, task, now):
        """Change the command source without changing the firmware or physics epoch."""
        if self.phase not in ("Mission", "Manual") or not self.busy or not self.events.empty():
            raise RuntimeError("The pilot cannot transfer control right now")
        self.sticks = NEUTRAL
        self._send()
        self.last_activity = self.last_input = now
        if self.mission and self.mission.name == "reference" and not self.publish_lease(False):
            self.mission.reason = "Could not revoke automatic control. Disarming."
            self.stop()
            return
        self.manual = task is None
        self.mission = task
        if task is None:
            self.phase, self.status = "Manual", "Manual control"
        else:
            self.phase, self.status = "Mission", f"Running {task.name}"

    def stop(self):
        """Cancel the sequence, send neutral, then request a normal disarm."""
        if self.mission is not None:
            self.mission.reason = self.mission.reason or "Stopped"
            if self.mission.name == "reference":
                self.publish_lease(False)
        self.sticks = NEUTRAL
        self.pending.clear()
        self.current = None
        self._send()
        self.phase, self.status = "Disarming", "Awaiting disarm"
        self.disarm_at = time.monotonic()
        self.until = self.disarm_at + 4.
        self.busy = True
        _set_armed(self.sub, False)

    def _begin(self, request, now):
        self.manual = request == "Manual"
        self.full = request == "Test all"
        self.command_hash = hashlib.sha256()
        self.pending = deque() if self.manual else deque(MOVES if self.full else [request])
        self.results, self.peak_pitch = [], 0.
        self.done = False
        self.busy = True
        self.phase, self.status = "Arming", "Waiting for heartbeat"
        self.until = now + 5.
        self._send()
        self.arm_error = ""
        try:
            _set_armed(self.sub, True)
        except _ArmDenied as exc:
            self.arm_error = str(exc)
            self.manual = self.full = False
            self.stop()

    def runtime_identity(self):
        """Confirm the device and resolved loadout reported by the active plant."""
        from .physics.engines import _use_cuda_graph
        from .station_setup import Setup
        from .physics.r147 import LIVE_PROFILE

        info = self.latest.get("runtime")
        if not info:
            return None
        device = self.options.device
        setup = self.expected_setup or Setup()
        # The managed runner expands the historical "current" alias before reporting.
        expected = "bluerov2_standard" if self.options.profile == "current" else self.options.profile
        if ((self._managed_run and info.get("run") != self.run_id)
                or info.get("engine") != self.options.engine or info.get("device") != device
                or info.get("device_actual") != ("cuda:0" if device == "cuda" else "cpu")
                or info.get("cuda_graph") is not _use_cuda_graph(self.options.engine, device, self.options.cuda_graph)
                or ("base_profile" in info and info["base_profile"] != expected)
                or (expected == LIVE_PROFILE
                    and (info.get("base_profile") != LIVE_PROFILE or info.get("profile") != LIVE_PROFILE))
                or info.get("setup") != setup.wire()
                or self.scene_digest is not None and info.get("scene_sha256") != self.scene_digest):
            raise RuntimeError("Station and plant identity mismatch")
        return {k: v for k, v in info.items() if k != "seq"}

    def _complete(self):
        self.busy = False
        self.phase = "Ready"
        self.done = True
        if self.arm_error:
            self.status = self.arm_error
            return
        if self.mission is not None:
            self.status = self.mission.reason
            self.mission = None
            return
        if self.manual:
            self.manual = False
            self.status = "Manual stopped"
            return
        ok = sum(r["passed"] for r in self.results)
        count = len(MOVES) if self.full else 1
        self.status = f"{ok}/{count} passed" if len(self.results) == count else f"Stopped · {len(self.results)}/{count} run"
        if self.full and len(self.results) == len(MOVES):
            identity = self.runtime_identity()
            if not identity:
                raise RuntimeError("Missing station runtime identity")
            trial = uuid4().hex[:12]
            setup = identity["setup"]
            data = dict(identity, run=self.run_id, trial=trial, vehicle="bluerov2_" + setup["vehicle"],
                        input_sha256=self.command_hash.hexdigest(), armed=False, passed=ok,
                        peak_pitch_deg=round(float(self.peak_pitch), 3), motions=self.results)
            if self.options.report:
                base = self.options.report
                label = "-".join((setup["vehicle"], setup["world"], setup["tool"], setup["sonar"],
                                  "dvl" if setup["dvl"] else "no-dvl", identity["device"], self.run_id, trial))
                path = base.with_name(f"{base.stem}-{label}.json")
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x") as stream:
                    json.dump(data, stream, indent=2, allow_nan=False)
                    stream.write("\n")
                self.last_report = path
                print(f"[motion] report={path}", flush=True)
            print(f"[motion] {self.status} • pitch peak {self.peak_pitch:.2f} deg • disarmed", flush=True)

    def tick(self):
        """Advance one iteration and fail closed when the local session is lost."""
        if self.process.poll() is not None:
            raise RuntimeError("Local physics process exited")
        self._read_frame()
        now = time.monotonic()
        vehicle = self.latest.get("vehicle", {})
        online = (self.fresh("vehicle") and vehicle.get("connected") and
                  self.fresh("clock") and now - self.last_frame < 1.)
        if self.expected_setup is not None:
            online = online and self.fresh("runtime") and self.runtime_identity() is not None
        armed = vehicle.get("armed")
        reference = self.phase == "Mission" and self.mission.name == "reference"
        # Retry the current intent, never an old guidance packet after handover.
        if not reference and (self._lease_retry or self.recording and now - self.last_lease >= .045):
            self.publish_lease(False)
        if self.phase == "Warmup" and now >= self.until and online and armed is False:
            self.phase, self.status = "Ready", "Choose a pulse or run all axes"
        # A queued start and an emergency stop can arrive on different sockets
        # in the same poll. Drain the batch before sending any arm request.
        request = None
        while not self.events.empty():
            event = self.events.get()
            if event == "Stop" or request is None:
                request = event
        if request == "Stop" and self.phase != "Disarming":
            if self.busy or armed is True:
                self.stop()
            return
        if (request is not None and self.phase == "Ready" and online and armed is False
                and request in (*MOVES, "Test all", "Manual")):
            self._begin(request, now)
            if self.phase == "Disarming":
                return
        if not self.busy:
            return
        if self.phase == "Disarming":
            if online and armed is False:
                try:
                    heartbeat = self.sub.read("HEARTBEAT", timeout=0, max_age=now - self.disarm_at)
                except TimeoutError:
                    heartbeat = None
                if heartbeat and not (heartbeat["base_mode"] & 128):
                    self._complete()
                    return
            if now > self.until:
                raise RuntimeError("Disarm unconfirmed, stopping local SITL")
            return
        if not online:
            self.stop()
            return
        if self.phase == "Arming":
            if armed:
                if self.manual:
                    self.phase, self.status = "Manual", "Manual control"
                    self.last_input = self.last_activity = now
                    self.sticks = NEUTRAL
                else:
                    self.phase, self.until = "Settle", now + .75
            elif now > self.until:
                self.stop()
                return
        elif not armed:
            self.stop()
            return
        if self.phase == "Mission":
            demand = self.mission.demand(self, now)
            if demand is None:
                self.stop()
            elif now - self.last_send >= .038:
                self._send(axes=demand)
                if reference:
                    self.publish_lease(True)
            return
        if self.phase == "Manual":
            age = now - self.last_input
            if age >= 1. or now - self.last_activity >= 30.:
                self.stop()
                return
            if age >= .25:
                self.sticks = NEUTRAL
            if now - self.last_send >= .038:
                self._send(axes=self.sticks)
            return
        if self.phase == "Settle" and now >= self.until:
            if not self.pending:
                self.stop()
                return
            self.current = self.pending.popleft()
            self.frames, self.readings, self.motors = [], [], []
            self._last_sensor = -1
            self.phase = "Moving"
            self.status = (f"{len(self.results)+1}/{len(MOVES)} · " if self.full else "") + self.current
            self.until = now + MOVES[self.current][2]
        if self.phase == "Moving":
            self._sample()
            if now >= self.until:
                self._send()
                if self.actuator_names != self.propulsion_names:
                    from .actuator_layout import channel_indices
                    idx = np.asarray(channel_indices(self.actuator_names, self.propulsion_names))
                    self.frames = [np.concatenate((f[:-len(self.actuator_names)], f[idx-len(self.actuator_names)]))
                                   for f in self.frames]
                row = score(self.current, self.frames, self.readings, self.motors)
                self.results.append(row)
                print("[motion]", json.dumps(row), flush=True)
                self.current = None
                self.phase, self.until = "Settle", now + (2.4 if self.pending else 1.2)
                self.status = f"{row['motion']}  {row['delta']:+.2f} {row['unit']}"
        if now - self.last_send >= .038:
            self._send(self.current)
