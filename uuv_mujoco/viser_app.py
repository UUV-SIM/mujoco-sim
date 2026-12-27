"""BlueROV2 web controls and instruments with a separate MuJoCo Viewer or optional Viser."""
import asyncio
from collections import deque
from importlib.util import find_spec
import json
import math
from pathlib import Path
import time
from urllib.parse import parse_qs, urlsplit

from ._station_photos import _photos
from .actuator_layout import frame_thrust
from .calibration_jobs import VehicleJobs
from .physics.thruster_mapping import BLUEROV2_SERVO_MAP
from .pilot import MOVES, NEUTRAL, SCENE
from .station_sensors import current_sample
from .station_session import LiveView, Simulation
from .station_setup import Setup, ToolFeedback, current_echo, tool_packet
from .station_modes import FlightModes
from .station_transport import relay, viser_protocol
from .station_viewer import NativeViewer
from .station_visual import VisualFeed, sensor_reports
from .subsea.gateway import MissionGateway

STATIC = Path(__file__).with_name("station")
SENSORS = ("imu", "bar30", "dvl", "ping360")
VIEWER_MODES = ("mujoco", "viser", "none")
MISSIONS = "/missions"


def _preview_mounts(message):
    """Validate a value-only draft without reaching any pilot command or file API."""
    token = message.get("preview")
    if type(token) is not int or not 0 <= token < 2**53:
        return None
    try:
        setup = Setup.parse(message.get("setup"), {})
        return dict(preview=token, sensor_mounts=setup.mount_wire())
    except (TypeError, ValueError, OverflowError) as exc:
        return dict(preview=token, error=str(exc)[:240])


def _measurements(packet):
    imu, bar, dvl, ping = map(packet, SENSORS)
    angle = ping.get("angle_grad")
    valid = dvl.get("valid")
    return dict(
        sensor_seq=[s.get("seq") for s in (imu, bar, dvl, ping)],
        capture=[s.get("capture_s") for s in (imu, bar, dvl)],
        gyro=imu.get("gyro_rad_s"), accel=imu.get("accel_m_s2"),
        frd=dvl.get("velocity_frd_m_s") if valid else None,
        alt=dvl.get("altitude_m") if valid else None,
        pressure=bar.get("pressure_pa"), ping=None if angle is None else .9*angle,
    )


def panel(pilot):
    """Sample telemetry. Never substitute pose, commanded sticks or zeros for missing sensors."""
    def packet(key):
        return pilot.latest.get(key, {}) if pilot.fresh(key) else {}

    def fcu(message, names):
        try:
            row = pilot.sub.read(message, timeout=0, max_age=.2 if message=="SERVO_OUTPUT_RAW" else .6)
            values = [row[key] for key in names]
            if all(math.isfinite(v) for v in values):
                return values
        except (TimeoutError, KeyError, TypeError):
            pass
        return None

    from .physics.engines import _use_cuda_graph

    stamp = time.monotonic()
    vehicle, power = packet("vehicle"), packet("battery")
    clock = packet("clock")
    frame = pilot.frame if stamp - pilot.last_frame < .4 else None
    channels = getattr(pilot, "propulsion_names", BLUEROV2_SERVO_MAP)
    actuators = getattr(pilot, "actuator_names", channels)
    attitude = fcu("ATTITUDE", ("roll", "pitch", "yaw"))
    return dict(
        stamp=stamp, sim=clock.get("sim_ns"), phase=pilot.phase, status=pilot.status,
        online=bool(clock and vehicle.get("connected") and frame is not None),
        armed=vehicle.get("armed"), manual=pilot.manual, engine=pilot.options.engine,
        device=pilot.options.device,
        cuda_graph=_use_cuda_graph(pilot.options.engine, pilot.options.device, pilot.options.cuda_graph),
        enabled=vehicle.get("manual_enabled"), feedback=vehicle.get("manual_active"),
        input_seq=vehicle.get("last_manual_seq"), rejected=vehicle.get("rejected"),
        result=pilot.results[-1] if pilot.results else None,
        **_measurements(packet),
        power=power.get("power_w"), amps=power.get("current_a"), volts=power.get("voltage_v"),
        attitude=[math.degrees(a) for a in attitude] if attitude else None,
        pwm=fcu("SERVO_OUTPUT_RAW", [f"servo{i}_raw" for i in range(1, len(channels)+1)]),
        force=frame_thrust(frame, actuators, channels),
    )


def _check_live_clock(row):
    """Require a measured simulation clock before accepting a new live CUDA maneuver."""
    if row["device"] != "cuda" or row["armed"] is not False or not row["enabled"]:
        return
    ratio = row["rtf"]
    if ratio is None or not math.isfinite(ratio) or ratio < .8:
        row["enabled"] = False
        row["status"] = ("Waiting for the CUDA simulation clock" if ratio is None else
                         "Slow CUDA clock. Check GPU load and enable CUDA Graph before starting control.")


def _request_servo_stream(sub):
    # Request 20 Hz on the local simulated FCU so released sticks do not leave
    # the previous PWM visible until the next slow default status packet.
    from mavsdk.plugins.mavlink_direct import MavlinkMessage
    if not getattr(sub, "_plant_socket", None):
        raise RuntimeError("Local SITL required")
    fields = dict(command=511, param1=36, param2=50000, target_system=sub._sysid, target_component=1)
    request = MavlinkMessage(message_name="COMMAND_LONG", target_system_id=sub._sysid,
                             target_component_id=1, fields_json=json.dumps(fields))
    reply = sub._direct.send_command(request)
    ack = json.loads(reply.fields_json)
    if (reply.message_name != "COMMAND_ACK" or reply.system_id != sub._sysid or reply.component_id != 1
            or ack.get("command") != 511 or ack.get("result") != 0):
        raise RuntimeError(f"SERVO_OUTPUT_RAW rate request failed: {ack}")
    print("[station] FCU accepted SERVO_OUTPUT_RAW at 20 Hz", flush=True)


def write_station_sample(stream, pilot, row):
    """Sample the private plant pose alongside delivered instruments and FCU telemetry."""
    truth = None
    frame = pilot.frame
    if frame is not None and 0. <= time.monotonic() - pilot.last_frame < .4:
        truth = dict(t_s=float(frame[0]), display_contacts=int(frame[1]),
                     position_m=frame[2:5].tolist(), wxyz=frame[5:9].tolist(),
                     qpos=frame[2:len(frame)-len(pilot.actuator_names)].tolist(),
                     qvel=pilot.velocity.tolist() if pilot.velocity is not None else None,
                     layout=getattr(pilot, "joint_layout", None),
                     steps=pilot.integration_steps, contact_steps=pilot.solver_contact_steps,
                     max_contacts=pilot.max_contacts)
    visual = {k: v for k, v in row.get("visual_v1", {}).items() if k != "frames"}
    identity = pilot.runtime_identity() if pilot.fresh("runtime") else None
    sample = dict(row, visual_v1=visual, truth=truth, runtime=identity, sticks=pilot.sticks,
                  command_seq=pilot.seq, source="mission" if pilot.phase == "Mission" else
                  "manual" if pilot.phase == "Manual" else "test" if pilot.phase == "Moving" else "idle")
    stream.write(json.dumps(sample, allow_nan=False, separators=(",", ":")) + "\n")


def _echo_image(pilot, packet, frame, gain, floor, mono):
    """Apply the display transfer function to a delivered linear image only."""
    from types import SimpleNamespace
    import numpy as np
    from .bridge.assembly_observations import ECHO_STAMP, echo_key
    from .station_visual import _jpeg
    from .subsea.echo import EchoConfig, fan_rgb

    if frame is None:
        # Query the existing local peer only for custom display settings. The
        # default view and the flight loop carry no raw image traffic.
        setup = pilot.expected_setup
        config = EchoConfig.live(setup.seed, range_m=setup.echo_range_m, hz=setup.echo_hz,
                                 mode="near" if setup.echo_range_m <= 30 else "far")
        stamp = ECHO_STAMP.pack(packet["epoch"], packet["seq"], packet["capture_s"])
        for reply in pilot.link.get(echo_key(pilot.run_id), payload=stamp, timeout=.15):
            if reply.ok is None:
                continue
            raw = reply.ok.payload.to_bytes()
            if len(raw) != len(stamp) + 4 * config.bins * config.beams or not raw.startswith(stamp):
                continue
            pixels = np.frombuffer(raw, dtype="<f4", offset=len(stamp)).reshape(config.bins, config.beams)
            if np.isfinite(pixels).all() and pixels.min() >= 0:
                frame = SimpleNamespace(intensity=pixels, config=config, valid=True)
                break
    if frame is None:
        return None
    return _jpeg(fan_rgb(frame, width=560, gain_db=gain, floor_db=floor, color=not mono))


def _jpeg_response(run, packet, image):
    from websockets.datastructures import Headers
    from websockets.http11 import Response

    return Response(200, "OK", Headers({
        "Content-Type": "image/jpeg", "Cache-Control": "no-store", "Connection": "close",
        "Content-Length": str(len(image)), "X-UUV-Run": run, "X-UUV-Seq": str(packet["seq"]),
        "X-UUV-Valid": "true", "X-UUV-Capture-S": str(packet["capture_s"]),
        **({"X-UUV-Wave-Return-S": str(packet["wave_return_s"])} if "wave_return_s" in packet else {}),
        "X-UUV-Arrival-S": str(packet["arrival_s"])}), image)


class Console:
    """Coordinate one operator and any number of observers on one SSH forward."""

    def __init__(self, pilot, port, *, offline=False, viewer_mode="mujoco", missions=True, field_review=None, reference=None,
                 no_camera=False, water="coastal"):
        if viewer_mode not in VIEWER_MODES:
            raise ValueError("Invalid station viewer")
        self.viewer_mode = viewer_mode
        self.no_camera, self.water = no_camera, water
        self.reference = None if no_camera else reference
        self.replay = None
        self.replay_serial = 0
        self._echo_lock = asyncio.Lock()
        self._echo_pending = 0
        self.record_owner = None
        self.saving = False
        self.native = None
        self.has_viser = not offline and find_spec("viser") is not None
        self.has_missions = not offline and missions
        self.offline = offline
        self.pilot, self.port = pilot, port
        self.vehicles = VehicleJobs()
        self.missions = MissionGateway(field_review if self.has_missions else None)
        self.owner = None
        self.modes = FlightModes()
        self.simulation: Simulation | None = None
        self.configuring = None
        self.setup_error = ""
        self._accept_after = 0.
        self._closing = False
        self.viewer = self.scene = None
        self.scene_path = SCENE
        self.show_path = True
        self.samples = deque(maxlen=24)
        self.screen = {}
        self.station_log = None
        self.next_sample = 0.
        self.clients = set()
        self.last_command = {}
        self._imu_seq = -1
        self.visual = None
        self.visual_seq = 0
        self.tool_feedback = ToolFeedback()

    def _live_pilot(self, armed):
        """Use current pilot data even after navigation closes the pilot socket."""
        p = self.pilot
        vehicle = p.latest.get("vehicle", {})
        return (p.fresh("clock") and p.fresh("vehicle") and vehicle.get("connected") is True
                and vehicle.get("armed") is armed and 0 <= time.monotonic() - p.last_frame < .4)

    def _idle(self):
        p = self.pilot
        return (p is not None and self.owner is None and not self.modes.pending
                and not p.busy and p.phase == "Ready" and self._live_pilot(False))

    def _can_enter_missions(self):
        p = self.pilot
        return bool(self.has_missions and not self.configuring and p is not None and self.owner is not None
                    and p.busy and p.manual and p.phase == "Manual" and self._live_pilot(True)
                    and not self.modes.pending and p.events.empty())

    def _record_status(self):
        """Latch Stop through the asynchronous write and release ownership on terminal reports."""
        report = self.pilot.latest.get("runtime", {}).get("mission", {})
        if report.get("saved") or report.get("record_error"):
            self.saving = self.pilot.recording = False
            self.record_owner = None
        elif report.get("saving"):
            self.saving = True
        return report

    def _can_configure(self):
        if self.simulation is None:
            return False
        report = self._record_status()
        return (not self.configuring and not self.missions.busy and not self.saving
                and not self.pilot.recording and not report.get("recording")
                and self._idle() and self.pilot.events.empty())

    async def _replace(self, setup, launch=None):
        old = self.simulation
        if old is None:
            return
        staged = None
        try:
            build = asyncio.create_task(asyncio.to_thread(
                Simulation, launch or old.launch, _request_servo_stream, setup, old.generation + 1))
            try:
                staged = await asyncio.shield(build)
            except asyncio.CancelledError:
                staged = await build
                raise
            if self._closing or not self._idle() or self.missions.busy or not self.pilot.events.empty():
                self.setup_error = "The pilot changed during setup. Current simulation kept."
                return
            self._close_scene()
            if self.native:
                self.native.close()
                self.native = None
            previous_visual, self.visual = self.visual, None
            self.simulation, self.pilot = staged, staged.pilot
            self.scene_path = staged.path
            staged = None
            self.modes = FlightModes()
            self.missions.reset()
            self.tool_feedback = ToolFeedback()
            self.screen = {}
            self.samples.clear()
            self._imu_seq = -1
            self.show_path = True
            self.next_sample = 0.
            self._accept_after = time.monotonic()
            try:
                if self.viewer_mode == "mujoco" and not self.replay:
                    self.native = NativeViewer(self.scene_path)
                    self.native.start()
            finally:
                try:
                    if previous_visual:
                        await asyncio.to_thread(previous_visual.close)
                finally:
                    await asyncio.to_thread(old.close)
        except Exception as exc:
            self.setup_error = ("Could not start the new setup. Current simulation kept."
                                if self.simulation is old else "Setup loaded. Check the station log.")
            print(f"[station] {self.setup_error} {exc!r}", flush=True)
        finally:
            if staged is not None:
                await asyncio.to_thread(staged.close)
            self.configuring = None

    def _configure(self, msg):
        if self.simulation is None or not self._can_configure():
            return
        generation = msg.get("generation")
        if type(generation) is not int or generation != self.simulation.generation:
            return
        setup, launch = self.simulation.setup, self.simulation.launch
        if msg["action"] == "reset":
            if msg.get("run") != self.pilot.run_id or {"setup", "visual_request", "runtime"} & msg.keys():
                return
        else:
            try:
                setup, launch = setup.reconfigure(msg.get("setup"), msg.get("visual_request", {}),
                                                  msg.get("runtime", {}), launch)
            except (TypeError, ValueError, OverflowError) as exc:
                self.setup_error = str(exc)[:240]
                return
            if setup == self.simulation.setup and launch == self.simulation.launch:
                return
        self.setup_error = ""
        self.configuring = asyncio.create_task(self._replace(setup, launch))

    def _tool(self, client, msg):
        p = self.pilot
        if (self.simulation is None or client is not self.owner or not p.manual
                or p.phase != "Manual" or not p.events.empty() or self.modes.pending
                or not self._live_pilot(True)):
            return
        now = time.monotonic()
        kind = self.simulation.setup.tool
        command = tool_packet(kind, msg, now)
        if not command:
            return
        state = p.latest.get("tool")
        fresh = 0 <= now - p.arrivals.get("tool", -math.inf) < .25
        if not self.tool_feedback.accepts(kind, msg, state, fresh):
            return
        sock = p.sub._plant_socket
        if sock is not None:
            try:
                sock.send(command)
                self.tool_feedback.sent(msg)
                p.last_activity = now
            except BlockingIOError:
                pass

    def _change_mode(self, client, name, stamp):
        p = self.pilot
        if not self.screen.get("online") or not self.screen.get("enabled") or not p.events.empty():
            return
        idle = p.phase == "Ready" and not p.busy and self.owner is None
        driving = (p.phase == "Manual" and p.manual and p.busy
                   and self.owner is client and p.sticks == NEUTRAL)
        if (idle or driving) and self.screen.get("armed") is driving and self._live_pilot(driving):
            self.modes.request(p.sub, name, driving, stamp)

    def _switch_source(self, replay):
        """Retire only the observer. A parked, disarmed live run retains its identity."""
        self._close_scene()
        if self.visual:
            self.visual.close()
            self.visual = None
        self.replay = replay
        self.samples.clear()
        self.screen = {}
        self._accept_after = time.monotonic()
        self.next_sample = 0.
        self.setup_error = ""

    def _open_recording(self, source):
        from .station_replay import Playback
        if source == "saved" and self.screen.get("saved"):
            path = self.simulation.record_path
            key = None
        elif self.reference and source in ("chase", "valve"):
            path = self.reference / "trace"
            key = source
        else:
            return
        try:
            self.replay_serial += 1
            self._switch_source(Playback(path, 2**32 + self.replay_serial, key))
        except (ValueError, OSError, RuntimeError) as exc:
            self.setup_error = f"Cannot open recording: {exc}"

    def command(self, client, msg):
        """Only the active browser may steer. All local clients may stop the simulation."""
        p = self.replay or self.pilot
        source = self.replay or self.simulation
        if p is None or not isinstance(msg, dict):
            return
        action = msg.get("action")
        if action == "Stop" and not self.replay:
            p.events.put("Stop")
            return
        # A recording reserves the same operator slot even before the pilot arms.
        if self.record_owner is not None and self.record_owner is not client:
            return
        # Scene transforms are shared. Never move another observer's view.
        # Connected clients keep their independent orbit, optics and water controls.
        if action in ("Orbit", "Side", "Pool", "Tool", "trail"):
            if (not self.scene or self.configuring or len(self.clients) > 1 or
                    (self.owner is not None and self.owner is not client)):
                return
            if source:
                number = msg.get("command_id")
                if (msg.get("run") != p.run_id or type(msg.get("generation")) is not int
                        or msg["generation"] != source.generation
                        or type(number) is not int or not self.last_command.get(client, -1) < number < 2**53):
                    return
                self.last_command[client] = number
            if action == "trail":
                if type(msg.get("value")) is bool:
                    self.show_path = msg["value"]
            elif action != "Tool" or (source and source.setup.tool != "none"):
                self.scene.view(action)
            return
        if self.configuring or (self.missions.busy and action in
                                (*MOVES, "Manual", "Test all", "sticks", "set_mode", "tool", "configure", "reset")):
            return
        stamp = msg.get("stamp")
        if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not 0 <= time.monotonic() - stamp < .25:
            return
        if stamp < self._accept_after:
            return
        if source:
            visual = self.screen.get("visual_v1")
            if visual:
                number, seq = msg.get("command_id"), msg.get("seq")
                if (type(number) is not int or not self.last_command.get(client, -1) < number < 2**53
                        or msg.get("run") != p.run_id or type(msg.get("generation")) is not int
                        or msg["generation"] != source.generation
                        or type(seq) is not int or not 0 <= visual["seq"] - seq <= 5
                        or not any(s["stamp"] == stamp and s.get("visual_v1", {}).get("seq") == seq
                                   for s in reversed(self.samples))):
                    return
                self.last_command[client] = number
            if (("run" in msg and msg["run"] != p.run_id) or
                    ("generation" in msg and msg["generation"] != source.generation)):
                return
            if self.replay:
                if not visual or len(self.clients) > 1:
                    return
                if action == "replay_exit" and self.pilot:
                    self._switch_source(None)
                elif action in ("replay_seek", "replay_play", "replay_rate"):
                    self.replay.control(action, msg.get("value"), time.monotonic())
                return
            if action == "replay_open":
                if visual and len(self.clients) == 1 and self._can_configure():
                    self._open_recording(msg.get("source", "saved"))
                return
            if action in ("record_start", "record_stop"):
                report = self._record_status()
                if (self.saving or report.get("record_error") or not visual or not report or not p.options.record_path or not p.events.empty()
                        or self.owner not in (None, client) or self.record_owner not in (None, client)
                        or not self.screen.get("online") or not p.fresh("runtime") or report.get("saved")):
                    return
                starting = action == "record_start"
                if starting == p.recording or starting == bool(report.get("recording")):
                    return
                p.recording = starting
                self.saving = not starting
                self.record_owner = client if starting else None
                p.publish_lease(p.phase == "Mission" and p.mission.name == "reference")
                return
            if action in ("mission_start", "mission_keep", "mission_manual"):
                if msg.get("mission") == "reference" and not visual:
                    return
                if (not self.has_missions or client is not self.owner or self.modes.pending
                        or msg.get("run") != p.run_id or type(msg.get("generation")) is not int
                        or not p.events.empty() or not self._live_pilot(True)
                        or not self.screen.get("online") or not self.screen.get("enabled")):
                    return
                if action == "mission_start":
                    if msg.get("mission") == "reference" and self.simulation.setup.fixture == "inspection":
                        echo = current_echo(p)
                        if not echo or not echo["valid"]:
                            self.missions.error = "Inspection needs a fresh, valid ECHO observation"
                            return
                    if self.simulation.setup.tool != "none" and (
                            not p.fresh("tool") or p.latest["tool"].get("pwm") != 1500):
                        self.missions.error = "Wait for fresh manipulator feedback and neutral jaws"
                        return
                    if p.options.device == "cuda" and (self.screen.get("rtf") or 0.) < .8:
                        self.missions.error = "CUDA clock below 0.8 RTF"
                        return
                if self.missions.transfer(p, msg, self.screen.get("flight_mode"), time.monotonic()):
                    if action != "mission_keep":
                        self._accept_after = time.monotonic()
                return
        if self.simulation and action in (*MOVES, "Test all") and not self.simulation.setup.motion_tests:
            return
        if action in ("configure", "reset"):
            self._configure(msg)
        elif action == "tool":
            self._tool(client, msg)
        elif action == "set_mode":
            self._change_mode(client, msg.get("mode"), stamp)
        elif action == "sticks":
            axes = msg.get("axes")
            if self.owner is client and (not self.modes.pending or axes == [0, 0, 0, 0]):
                if (self.simulation and self.simulation.setup.vehicle == "scout"
                        and isinstance(axes, list) and len(axes) == 4 and axes[1] != 0):
                    return
                p.steer(axes, stamp)
        elif (action in (*MOVES, "Manual", "Test all") and not self.modes.pending and p.phase == "Ready"
              and self.owner is None and self.screen.get("online")
              and self.screen.get("armed") is False and self.screen.get("enabled")):
            self.owner = client
            p.events.put(action)

    def _visual_report(self, row):
        from .subsea.arm_envelope import MIN_FOLD

        source = self.replay or self.simulation
        p, setup = self.replay or self.pilot, source.setup
        identity = self.replay.identity if self.replay else (p.runtime_identity() if p.fresh("runtime") else None)
        if identity is None:
            row.update(online=False, enabled=False, setup_allowed=False)
        if self.visual is None:
            if source.scene is not None:
                model = source.scene.model
            else:
                import mujoco
                model = mujoco.MjModel.from_xml_path(str(self.scene_path))
            self.visual = VisualFeed(p.run_id, model)
            self.visual.water = self.water
            if self.replay and self.replay.clip:
                self.visual.clip = self.replay.clip
                self.visual.camera_ids.append("recorded_rtx")
        self.visual_seq += 1
        active = row["online"] and not row["configuring"]
        if active and not self.no_camera:
            frames = self.visual.publish(self.visual_seq, p.frame, p.last_frame)
            if frames and not self.replay and row.get("armed") is False:
                self.visual.prewarm(self.visual_seq)
        else:
            self.visual.clear()
            frames = []
        count = len(p.propulsion_names)
        values = (row["force"], row["pwm"])
        commands = (active and not self.replay and not row["missions_open"] and count == len(setup.labels)
                    and all(x is None or len(x) == count for x in values))
        info = identity or {}
        report = dict(run=p.run_id, seq=self.visual_seq, backend=info.get("engine"),
                      profile=info.get("profile"), device=info.get("device_actual"),
                      controller=info.get("controller"),
                      motor_count=count, can_control=commands, capabilities={"request": True},
                      camera_ids=[] if self.no_camera else self.visual.camera_ids, frames=frames, sensors=sensor_reports(p, row["sim"]))
        if identity:
            report.update(scene_sha256=info["scene_sha256"], profile_sha256=info.get("profile_sha256"))
            if setup.tool != "none":
                report.update(asset_id="newton-r3", quality=setup.quality, asset_status="ready")
            if setup.sonar == "echo":
                report["echo_tilt_deg"] = setup.echo_tilt_deg
        if not self.replay and any(m.camera_mode != "light" for m in setup.sensor_mounts):
            report["photo_clock"] = [p.latest.get("clock", {}).get("epoch"), p._mount_generation]
        row.update(visual_v1=report, arm_min_fold_rad=MIN_FOLD)

    def update(self):
        """Keep the local view live without a browser and sample instruments at 20 Hz."""
        p = self.pilot
        if self.replay:
            if p:
                p.tick()
            now = time.monotonic()
            if now < self.next_sample:
                return
            self.next_sample = now + .05
            # Seek once before reading all channels at the same recorded instant.
            row = self.replay.panel(now, p is not None)
            row.update(_measurements(lambda key: self.replay.latest.get(key, {})))
            self.replay.setup.panel(self.replay, row)
            if self.viewer and self.viewer.get_clients() and self.scene:
                self.scene.trail = self.show_path
                self.scene.draw(self.replay.frame)
            row.update(view=self.scene.camera_mode if self.scene else "Orbit", trail=self.show_path,
                       scene=bool(self.viewer and self.viewer.get_clients()), native_viewer="off")
            self._visual_report(row)
            self.samples.append(row)
            self.screen = row
            return
        p.tick()
        self.modes.poll(p.sub)
        if not p.busy:
            self.owner = None
            if self.tool_feedback.previous is not None or self.tool_feedback.last_stamp >= 0.:
                self.tool_feedback = ToolFeedback()
        if self.native is not None:
            self.native.update(p.frame)
        if self.viewer and self.viewer.get_clients() and self.scene:
            self.scene.trail = self.show_path
            self.scene.draw(p.frame)
        now = time.monotonic()
        if now < self.next_sample or not self.clients:
            return
        self.next_sample = now + .05
        row: dict = panel(p)
        self.modes.display(p.sub, row)
        if p.phase == "Mission" and p.mission.mode != row["flight_mode"]:
            p.mission.reason = "Flight mode changed or heartbeat expired"
            p.stop()
            row.update(phase=p.phase, status=p.status)
        if self.simulation:
            row.update(generation=self.simulation.generation, configuring=bool(self.configuring),
                       setup_allowed=self._can_configure(), setup_error=self.setup_error or p.arm_error)
            self.simulation.setup.panel(p, row)
            row["has_reference"] = bool(self.reference)
            report = self._record_status()
            if report.get("record_error"):
                row["setup_error"] = report["record_error"]
            if report and p.options.record_path:
                row.update(recording=bool(report.get("recording")), saved=bool(report.get("saved")),
                           saving=self.saving, record_error=report.get("record_error"),
                           record_pending=self.saving or p.recording != bool(report.get("recording")))
                if report.get("active") and report.get("pwm"):
                    row["pwm"] = report["pwm"]
            if p.phase == "Manual" and self.owner is not None and self.simulation.setup.tool == "arm":
                self.tool_feedback.observe(row["tool_state"])
            if self.configuring:
                row.update(enabled=False, status="Preparing simulation…")
        # Preserve every delivered IMU sample between screen refreshes.
        row["imu_batch"] = []
        while self.pilot.imu_queue:
            sample = self.pilot.imu_queue.popleft()
            if sample["seq"] > self._imu_seq:
                row["imu_batch"].append([sample["capture_s"], sample["gyro_rad_s"], sample["accel_m_s2"]])
                self._imu_seq = sample["seq"]
        self.samples.append(row)
        first = self.samples[0]
        dt = row["stamp"] - first["stamp"]
        row["rates"] = [round((v-u)/dt, 1) if u is not None and v is not None and dt > .75 and v >= u else None
                        for u,v in zip(first["sensor_seq"],row["sensor_seq"])]
        t0, t1 = first["sim"], row["sim"]
        row["rtf"] = (t1-t0)/1e9/dt if t0 is not None and t1 is not None and dt > .75 and t1 >= t0 else None
        _check_live_clock(row)
        row["view"] = self.scene.camera_mode if self.scene else "Orbit"
        row["trail"] = self.show_path
        row["scene"] = bool(self.viewer and self.viewer.get_clients())
        row["native_viewer"] = self.native.status if self.native is not None else "off"
        row["missions_allowed"] = self._can_enter_missions()
        row["missions_open"] = self.missions.busy
        row["mission"] = self.missions.state(p)
        row["mission"]["available"] = self.has_missions
        if self.simulation:
            if self.missions.task and self.missions.task.name == "reference" and (
                    self.missions.task.token == report.get("token")):
                row["mission"].update(score=report.get("score"), observation=report.get("observation"))
            self._visual_report(row)
        self.screen = row
        if self.station_log is not None:
            write_station_sample(self.station_log, p, row)

    async def _send(self, ws):
        last = None
        while True:
            row = self.screen
            if row and row is not last:
                packet = dict(row, mine=ws is self.owner, record_allowed=(
                    self.record_owner in (None, ws) and self.owner in (None, ws)))
                if "visual_v1" in row and not packet["record_allowed"]:
                    packet["visual_v1"] = dict(row["visual_v1"], can_control=False)
                await ws.send(json.dumps(packet, allow_nan=False, separators=(",", ":")))
                last = row
            await asyncio.sleep(.02)

    async def _control(self, ws):
        self.clients.add(ws)
        sender = asyncio.create_task(self._send(ws))
        try:
            async for raw in ws:
                if not isinstance(raw, str) or len(raw) > 65536:
                    continue
                try:
                    msg = json.loads(raw)
                    if not isinstance(msg, dict):
                        continue
                    if msg.get("action") == "preview_mounts":
                        reply = _preview_mounts(msg)
                        if reply is not None:
                            await ws.send(json.dumps(reply, allow_nan=False))
                    elif len(raw) <= 512 or msg.get("action") == "configure":
                        self.command(ws, msg)
                except (ValueError, OverflowError, RecursionError):
                    continue
        finally:
            self.clients.discard(ws)
            self.last_command.pop(ws, None)
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
            if self.record_owner is ws:
                self.record_owner = None
                self.pilot.recording = False
                self.saving = bool(self._record_status().get("recording"))
                if self.owner is None or self.owner is ws:
                    self.pilot.publish_lease(False)
            if self.owner is ws:
                self.pilot.events.put("Stop")
                self.owner = None

    def _close_scene(self):
        if self.viewer:
            try:
                if self.scene:
                    self.scene.close()
            finally:
                self.viewer.stop()
                self.viewer = self.scene = None

    def _open_scene(self):
        import viser
        if self.viewer is None:
            self.viewer = viser.ViserServer(host="127.0.0.1", port=self.port+1, verbose=False)
            self.viewer.gui.configure_theme(dark_mode=True, show_logo=False, show_share_button=False)
            self.viewer.gui.main_panel.minimize()
            try:
                source = self.replay or self.simulation
                scene = source.scene if source else None
                self.scene = LiveView(self.viewer, scene or self.scene_path, (self.replay or self.pilot).frame)
            except Exception:
                self._close_scene()
                raise

    async def _render(self, ws):
        from websockets.asyncio.client import connect

        self._open_scene()
        if not self.viewer:
            return
        url = f"ws://127.0.0.1:{self.viewer.get_port()}/"
        async with connect(url, proxy=None, compression=None, max_size=None, close_timeout=1,
                           subprotocols=[ws.subprotocol] if ws.subprotocol else None) as upstream:
            await relay(ws, upstream)

    async def _handle(self, ws):
        from websockets.exceptions import ConnectionClosed
        try:
            path = urlsplit(ws.request.path).path
            if path == "/calibrate":
                await self.vehicles.websocket(ws)
            elif path == "/scene":
                await self._render(ws)
            elif path == "/photos" and not self.offline:
                await _photos(self, ws)
            elif path == "/control" and not self.offline:
                await self._control(ws)
        except ConnectionClosed:
            pass

    async def _camera(self, ws, request):
        from websockets.datastructures import Headers
        from websockets.http11 import Response

        visual = self.visual
        if visual is not None and not self.configuring and self.screen.get("online"):
            image = await visual.get(request.path)
            if image is not None and self.visual is visual and not self.configuring and self.screen.get("online"):
                return Response(200, "OK", Headers({
                    "Content-Type": "application/octet-stream" if request.path.startswith("/camera.npz?") else "image/jpeg",
                    "Content-Length": str(len(image)),
                    "Cache-Control": "no-store", "Connection": "close"}), image)
        return ws.respond(404, "No matching live camera frame")

    async def _custom_echo(self, ws, source, packet, gain, floor, mono):
        pilot = self.replay or self.pilot
        frame = self.replay.session.ping if self.replay else None
        # Settings may change several times while the first render is in flight.
        # Keep one worker and a bounded backlog, including for a paused replay.
        if self._echo_pending >= 8 or (self.replay and frame is None):
            return ws.respond(404, "Sonar preview unavailable")
        self._echo_pending += 1
        try:
            async with self._echo_lock:
                if (self.configuring or source is not (self.replay or self.simulation)
                        or current_echo(pilot) is not packet):
                    return ws.respond(404, "Sonar frame expired")
                image = await asyncio.to_thread(_echo_image, pilot, packet, frame, gain, floor, mono)
        finally:
            self._echo_pending -= 1
        if (image is None or self.configuring or source is not (self.replay or self.simulation)
                or current_echo(pilot) is not packet):
            return ws.respond(404, "Sonar frame expired")
        return _jpeg_response(str(source.generation), packet, image)

    def _mounted_image(self, ws, source, query):
        """Serve only the current named camera or imager frame from memory."""
        from base64 import b64decode

        pilot = self.replay or self.pilot
        for mount in source.setup.sensor_mounts:
            if mount.kind not in ("camera", "echo") or query.get("id") != [mount.id]:
                continue
            packet = current_sample(pilot, mount)
            if (self.configuring or not packet or not packet["valid"]
                    or query != dict(id=[mount.id], run=[pilot.run_id], epoch=[str(packet["epoch"])],
                                     seq=[str(packet["seq"])])):
                break
            try:
                image = b64decode(packet["values"].get("jpeg"), validate=True)
            except (TypeError, ValueError):
                break
            if image.startswith(b"\xff\xd8") and image.endswith(b"\xff\xd9"):
                return _jpeg_response(pilot.run_id, packet, image)
        return ws.respond(404, "Mounted image unavailable")

    def _request(self, ws, request):
        from websockets.datastructures import Headers
        from websockets.http11 import Response
        host = request.headers.get("Host")
        if host not in (f"127.0.0.1:{self.port}", f"localhost:{self.port}"):
            return ws.respond(403, "Localhost only")
        path = urlsplit(request.path).path
        if path == "/scene" and not self.has_viser:
            return ws.respond(404, "Viser is unavailable")
        if request.headers.get("Upgrade", "").lower() == "websocket":
            allowed = ("/calibrate",) if self.offline else (
                "/calibrate", "/control", "/photos", "/scene")
            if self.replay and path == "/calibrate":
                return ws.respond(403, "Read-only replay")
            if path in allowed and request.headers.get("Origin") == f"http://{host}":
                return None
            return ws.respond(403, "Local station only")
        if self.has_missions and path in (MISSIONS, MISSIONS + "/"):
            return Response(303, "See Other", Headers({"Location": "/", "Content-Length": "0"}), b"")
        if self.has_missions and path.startswith((MISSIONS + "/maps/", MISSIONS + "/field/")):
            return self.missions.request(ws, path[len(MISSIONS):])
        source = self.replay or self.simulation
        if source and path.startswith("/maps/"):
            return self.missions.request(ws, path)
        if path in ("/camera.jpg", "/camera.npz") and source:
            return self._camera(ws, request)
        if path == "/mounted.jpg" and source:
            return self._mounted_image(ws, source, parse_qs(urlsplit(request.path).query, keep_blank_values=True))
        if path == "/echo.jpg" and source:
            from base64 import b64decode
            packet = current_echo(self.replay or self.pilot) if source.setup.sonar == "echo" else None
            run = str(source.generation)
            query = parse_qs(urlsplit(request.path).query, keep_blank_values=True)
            if (self.configuring or not packet or not packet["valid"]
                    or query.pop("run", None) != [run] or query.pop("seq", None) != [str(packet["seq"])]
                    or query.keys() - {"gain", "floor", "mono"} or any(len(v) != 1 for v in query.values())):
                return ws.respond(404, "No matching live imaging sonar")
            try:
                gain = float(query.get("gain", ["8"])[0])
                floor = float(query["floor"][0]) if "floor" in query else None
                mono = query.get("mono", ["0"])[0]
                if not -18 <= gain <= 30 or floor not in (None, -42.) or mono not in ("0", "1"):
                    return ws.respond(404, "Invalid sonar display settings")
                if gain != 8 or floor is not None or mono == "1":
                    return self._custom_echo(ws, source, packet, gain, floor, mono == "1")
                image = b64decode(packet["jpeg"], validate=True)
            except (TypeError, ValueError):
                return ws.respond(404, "Invalid sonar image")
            if not image.startswith(b"\xff\xd8") or not image.endswith(b"\xff\xd9"):
                return ws.respond(404, "Invalid sonar image")
            return _jpeg_response(run, packet, image)
        if path == "/health":
            return ws.respond(200, "uuv-sim-station")
        if path == "/" and self.offline:
            path = "/calibration"
        if path in ("/calibration", "/calibration.js", "/calibration.css"):
            mime = {"/calibration": "text/html", "/calibration.css": "text/css",
                    "/calibration.js": "text/javascript"}[path]
            data = (STATIC / ("calibration.html" if path == "/calibration" else path[1:])).read_bytes()
        elif path == "/scene":
            import viser
            data = (Path(viser.__file__).parent / "client/build/index.html").read_bytes()
            mime = "text/html"
        elif path in ("/", "/station.css", "/station.js"):
            mime = {"/":"text/html", "/station.css":"text/css", "/station.js":"text/javascript"}[path]
            data = (STATIC / (path[1:] or "index.html")).read_bytes()
            if path == "/":
                extra = "" if self.has_viser else ' data-viser="unavailable"'
                if self.has_missions:
                    extra += ' data-missions="enabled"'
                data = data.replace(b"<body>", f'<body data-viewer="{self.viewer_mode}"{extra}>'.encode(), 1)
        else:
            return ws.respond(404, "Not found")
        headers = Headers({"Content-Type": mime+"; charset=utf-8", "Content-Length": str(len(data)),
                           "Cache-Control": "no-store", "Connection": "close", "X-Frame-Options": "SAMEORIGIN"})
        return Response(200, "OK", headers, data)

    @staticmethod
    def _check_response(ws, request, response):
        """Cancel the HTTP handshake if the browser already abandoned an image."""
        from websockets.protocol import State

        if ws.state is State.CLOSED and urlsplit(request.path).path in ("/echo.jpg", "/mounted.jpg", "/camera.jpg", "/camera.npz"):
            raise asyncio.CancelledError

    async def run(self):
        """Expose the instruments and the optional Viser client on one loopback port."""
        from websockets.asyncio.server import serve
        try:
            async with serve(self._handle, "127.0.0.1", self.port, process_request=self._request,
                             process_response=self._check_response, select_subprotocol=viser_protocol,
                             compression=None, max_size=65536,
                             close_timeout=1, ping_timeout=10):
                print(f"[station] http://127.0.0.1:{self.port}/", flush=True)
                if self.offline:
                    await asyncio.Future()
                if self.viewer_mode == "mujoco" and not self.replay:
                    self.native = NativeViewer(self.scene_path)
                    self.native.start()
                    if self.native.status == "unavailable":
                        print("[station] No local viewer. Web instruments remain available.", flush=True)
                while True:
                    self.update()
                    await asyncio.sleep(.01)
        finally:
            self._closing = True
            if self.configuring:
                await asyncio.shield(self.configuring)
            if self.native is not None:
                self.native.close()
            if self.visual:
                await asyncio.to_thread(self.visual.close)
            self.vehicles.stop()
            self._close_scene()


def replay_console(path, port, viewer, *, reference=None, no_camera=False, water="coastal", field_review=None):
    """Open a recording in the shared station without constructing a live simulation."""
    from .station_replay import Playback
    console = Console(None, port, viewer_mode=viewer, field_review=field_review,
                      no_camera=no_camera, water=water)
    console._switch_source(Playback(path))
    return console


def main(argv=None):
    """Compatibility entry point for the local station."""
    from .simulator import main as launch
    return launch(argv, viewer="mujoco")


if __name__ == "__main__":
    raise SystemExit(main())
