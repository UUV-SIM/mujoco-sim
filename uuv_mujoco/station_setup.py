"""One validated pilot loadout. Only simulator-owned values cross into the runner."""
from dataclasses import dataclass, replace
import json
import math
import struct

from .physics.engines import DEFAULT_ENGINE
from .sensor_layout import SensorMount, sensor_layout_wire
from .station_sensors import current_samples

DEFAULT_PROFILE = "bluerov2_cfd"
LOADOUT = ("vehicle", "tool", "sonar", "dvl", "world")


def supports_assembly(engine, device):
    """The editor and live session must offer the same solver combinations."""
    return engine == DEFAULT_ENGINE and device in ("cpu", "cuda")


@dataclass(frozen=True)
class Setup:
    vehicle: str = "standard"
    tool: str = "none"
    sonar: str = "ping360"
    dvl: bool = True
    world: str = "pool"
    quality: str | None = None
    echo_tilt_deg: int | None = None
    fixture: str = "survey"
    seed: int = 0
    current: tuple[float, float, float] = (0., 0., 0.)
    start_offset: float = 0.
    cad: bool = True
    resistance: float = .08
    locked: bool = False
    echo_range_m: float = 10.
    echo_hz: float = 5.
    direct_force_dt: float | None = None
    sensor_mounts: tuple[SensorMount, ...] = ()

    def __post_init__(self):
        from .subsea.scene import TOOLS, VEHICLES, WORLDS

        if (self.vehicle not in VEHICLES or self.tool not in TOOLS or self.world not in WORLDS
                or self.sonar not in ("off", "echo", "ping360") or type(self.dvl) is not bool):
            raise ValueError("Choose a valid vehicle, manipulator, sonar, DVL and map.")
        if self.vehicle == "scout" and self.tool != "none":
            raise ValueError("Scout has no manipulator mount.")

        if self.quality is not None and (self.tool == "none" or self.quality not in ("proxy", "precise")):
            raise ValueError("Jaw quality needs a fitted Newton gripper or arm.")
        if self.echo_tilt_deg is not None and (self.sonar != "echo" or type(self.echo_tilt_deg) is not int
                                                or self.echo_tilt_deg not in (5, 20)):
            raise ValueError("Select a 5 or 20 degree mount with ECHO.")
        if self.tool != "none" and self.quality is None:
            object.__setattr__(self, "quality", "proxy")
        if self.sonar == "echo" and self.echo_tilt_deg is None:
            object.__setattr__(self, "echo_tilt_deg", 5)

        if (type(self.seed) is not int or type(self.cad) is not bool or type(self.locked) is not bool
                or not isinstance(self.current, (list, tuple)) or len(self.current) != 3
                or not all(type(x) in (int, float) and math.isfinite(x) for x in
                           (*self.current, self.start_offset, self.resistance, self.echo_range_m, self.echo_hz))
                or not .2 < self.echo_range_m <= 200. or not 0. < self.echo_hz <= 25.
                or 2*self.echo_range_m*self.echo_hz > 1500.
                or (self.sonar != "echo" and (self.echo_range_m != 10. or self.echo_hz != 5.))):
            raise ValueError("Invalid simulation environment or imager timing")
        object.__setattr__(self, "current", tuple(self.current))
        if self.direct_force_dt is not None and (type(self.direct_force_dt) not in (float, int)
                                           or not .0001 <= self.direct_force_dt <= .002):
            raise ValueError("Direct-force timestep must be in [0.0001, 0.002] seconds")
        # The scene resolves the same immutable mounts for live, finite and replay.
        object.__setattr__(self, "sensor_mounts", self.scene_config().sensor_mounts)
        if self.sensor_mounts:
            # Leave space for the setup and command envelope on the 64 KiB socket.
            if len(json.dumps(self.mount_wire(), separators=(",", ":"))) > 48 * 1024:
                raise ValueError("Sensor layout exceeds 48 KiB of compact JSON.")

    @classmethod
    def from_scene(cls, config, echo=None):
        sonar = "ping360" if config.ping360 else "echo" if config.sonar else "off"
        return cls(config.vehicle, config.tool, sonar, config.dvl, config.world,
                   "precise" if config.precise_jaws else None,
                   int(config.echo_tilt_deg) if config.sonar else None,
                   config.fixture, config.seed, config.current, config.start_offset, config.cad,
                   config.resistance, config.locked, echo.range_m if echo else 10., echo.hz if echo else 5.,
                   sensor_mounts=config.sensor_mounts)

    @classmethod
    def parse(cls, fields, visual_request=None):
        if not isinstance(fields, dict):
            raise ValueError("Incomplete simulation setup.")
        v1 = set(LOADOUT) | {"quality", "echo_tilt_deg"}
        keys = fields.keys() - {"sensor_mounts"}
        full = cls.__annotations__.keys() - {"sensor_mounts"}
        if visual_request is None and keys in (full, full - {"direct_force_dt"}, v1):
            # Private runner arguments and numeric ledgers carry the resolved fields.
            return cls(**fields)
        if keys != set(LOADOUT):
            raise ValueError("Incomplete simulation setup.")
        request = {} if visual_request is None else visual_request
        if not isinstance(request, dict) or request.keys() - {"quality", "asset_id", "echo_tilt_deg"}:
            raise ValueError("Unsupported visual request.")
        if "asset_id" in request or "quality" in request:
            if request.get("asset_id") != "newton-r3" or request.get("quality") not in ("proxy", "precise"):
                raise ValueError("Select newton-r3 and a specific jaw quality.")
        if "echo_tilt_deg" in request and request["echo_tilt_deg"] is None:
            raise ValueError("Missing ECHO mount angle.")
        return cls(**fields, quality=request.get("quality"), echo_tilt_deg=request.get("echo_tilt_deg"))

    def reconfigure(self, fields, request, options, launch):
        """Only replace explicit values. A sensor toggle preserves the water and solver."""
        from .physics.engines import _use_cuda_graph

        if not isinstance(request, dict):
            raise ValueError("Expected a visual request object.")
        allowed = {"engine", "device", "fixture", "seed", "current", "echo_hz", "echo_range_m"}
        if not isinstance(options, dict) or options.keys() - allowed:
            raise ValueError("Invalid runtime options.")
        # Older clients omit the layout. Only an explicit empty list removes it.
        if isinstance(fields, dict) and self.sensor_mounts and "sensor_mounts" not in fields:
            fields = dict(fields, sensor_mounts=self.sensor_mounts)
        selected = Setup.parse(fields, request)
        if selected.sonar != "echo" and options.keys() & {"echo_hz", "echo_range_m"}:
            raise ValueError("Range and rate require an ECHO imager.")
        same_echo = self.sonar == selected.sonar == "echo"
        setup = replace(selected, fixture=options.get("fixture", self.fixture), seed=options.get("seed", self.seed),
                        cad=self.cad, direct_force_dt=self.direct_force_dt,
                        current=options.get("current", self.current), start_offset=self.start_offset,
                        locked=self.locked, resistance=self.resistance,
                        quality=self.quality if self.tool == selected.tool and "quality" not in request
                        else selected.quality,
                        echo_tilt_deg=self.echo_tilt_deg if same_echo and "echo_tilt_deg" not in request
                        else selected.echo_tilt_deg,
                        echo_hz=options.get("echo_hz", self.echo_hz if same_echo else selected.echo_hz),
                        echo_range_m=options.get("echo_range_m", self.echo_range_m if same_echo
                                                 else selected.echo_range_m))
        engine = options.get("engine", launch.engine)
        device = options.get("device", launch.device)
        if not supports_assembly(engine, device):
            raise ValueError("Use Newton SolverMuJoCo on CPU or CUDA.")
        if (engine, device) != (launch.engine, launch.device):
            launch = replace(launch, engine=engine, device=device, cuda_graph=_use_cuda_graph(engine, device, None))
        setup.resolve_profile(launch.profile, launch.engine, launch.device)
        return setup, launch

    def mount_wire(self) -> list[dict]:
        """Serialize the optional layout for the private runner and station."""
        return sensor_layout_wire(self.sensor_mounts)

    def wire(self):
        row = dict(vars(self), current=list(self.current))
        if self.sensor_mounts:
            row["sensor_mounts"] = self.mount_wire()
        else:
            del row["sensor_mounts"]
        if self.direct_force_dt is None:
            del row["direct_force_dt"]
        return row

    def resolve_profile(self, requested, engine, device):
        """Resolve an omitted station profile for this particular assembly."""
        from .physics.r147 import LIVE_PROFILE

        if not supports_assembly(engine, device):
            raise ValueError("Use Newton SolverMuJoCo on CPU or CUDA.")
        if self.direct_force_dt is not None and requested not in (None, DEFAULT_PROFILE):
            raise ValueError("Direct-force control uses its original trim and drag")
        eligible = (self.direct_force_dt is None
                    and self.vehicle == "standard" and self.tool == "none" and self.cad
                    and self.current == (0., 0., 0.))
        if requested is None:
            return LIVE_PROFILE if eligible else DEFAULT_PROFILE
        self.validate_profile(requested)
        if requested == LIVE_PROFILE and not eligible:
            raise ValueError("Live R147 requires CPU or CUDA SolverMuJoCo, a Standard CAD hull without tools "
                             "and still water")
        return requested

    def validate_profile(self, profile):
        """Keep the Standard calibration and experiment profiles on their hull."""
        if profile.startswith("bluerov2_r147") and (self.vehicle != "standard" or self.tool != "none"):
            raise ValueError("R147 represents one lumped Standard configuration without additional tools")
        if self.vehicle != "standard" and profile not in (
                "current", "bluerov2_standard", "bluerov2_cfd", "bluerov2_cad", "bluerov2_cad_fine"):
            raise ValueError("A calibrated Standard profile cannot be applied to this vehicle")

    def scene_config(self):
        from .subsea.scene import SceneConfig

        return SceneConfig(vehicle=self.vehicle, tool=self.tool, world=self.world,
                           sonar=self.sonar == "echo", dvl=self.dvl, live_instruments=True, dt=self.direct_force_dt or .0005,
                           ping360=self.sonar == "ping360", precise_jaws=self.quality == "precise",
                           echo_mount_deg=self.echo_tilt_deg, fixture=self.fixture, seed=self.seed,
                           current=self.current, start_offset=self.start_offset, cad=self.cad,
                           resistance=self.resistance, locked=self.locked, sensor_mounts=self.sensor_mounts)

    @property
    def motion_tests(self):
        return self.vehicle == "standard" and self.dvl

    @property
    def labels(self):
        if self.vehicle == "scout":
            return ("Port", "Stbd", "Dive")
        horizontal = ("FR", "FL", "RR", "RL")
        return horizontal + (("VFR", "VFL", "VRR", "VRL") if self.vehicle == "heavy" else ("VR", "VL"))

    def panel(self, pilot, row):
        row.update(runtime_options=dict(engine=row.get("engine"), device=row.get("device"),
                                        fixture=self.fixture, seed=self.seed, current=list(self.current),
                                        echo_range_m=self.echo_range_m, echo_hz=self.echo_hz),
                   setup={k: getattr(self, k) for k in LOADOUT}, channels=self.labels, tool_state=None, echo_seq=None,
                   assembly_supported=supports_assembly(row.get("engine"), row.get("device")))
        if self.sensor_mounts:
            row["setup"]["sensor_mounts"] = self.mount_wire()
            row["sensor_samples"] = current_samples(pilot, self.sensor_mounts)
        from .station_propulsion import FRAMES
        row["mixer"] = FRAMES[self.vehicle][1]
        if row.get("pwm") is not None and len(row["pwm"]) != len(self.labels):
            row["pwm"] = None
        if self.vehicle == "scout" and row.get("pwm") is not None:
            # The panel shows port first. SimpleROV-3 transmits starboard first.
            right, left, dive = row["pwm"]
            row["pwm"] = [left, right, dive]
        if self.tool != "none" and pilot.fresh("tool"):
            row["tool_state"] = pilot.latest["tool"]
        if self.sonar == "echo":
            packet = current_echo(pilot)
            if packet is not None:
                row["echo"] = dict(run=row["generation"], **{k: v for k, v in packet.items() if k != "jpeg"})
                if packet["valid"]:
                    row["echo_seq"] = packet["seq"]
            row["sensor_seq"][3] = row["echo_seq"]


def current_echo(pilot):
    """Use one packet for the instrument row and the immutable image URL."""
    from .bridge.assembly_observations import ECHO_MIN_DELAY

    if not pilot.fresh("echo") or not pilot.fresh("clock"):
        return None
    packet, clock = pilot.latest["echo"], pilot.latest["clock"]
    profile = packet.get("profile", {})
    hz = profile.get("hz", 5.) if isinstance(profile, dict) else 5.
    if type(hz) not in (int, float) or not 0 < hz <= 25.:
        return None
    seq, valid, now = packet.get("seq"), packet.get("valid"), clock.get("sim_ns")
    capture, wave, arrival = (packet.get(k) for k in ("capture_s", "wave_return_s", "arrival_s"))
    if (type(seq) is not int or seq < 0 or type(valid) is not bool or type(now) is not int
            or packet.get("epoch") != clock.get("epoch")
            or not all(type(t) in (float, int) and math.isfinite(t) for t in (capture, wave, arrival))
            or not 0 <= capture < wave <= arrival <= now * 1.e-9 + 1.e-8
            or arrival - capture < ECHO_MIN_DELAY - 1.e-8 or now * 1.e-9 - capture > max(.4, 2. / hz)
            or (valid and not packet.get("jpeg"))):
        return None
    return packet


def runtime_info(args, selected, runtime):
    """Report the resolved solver, scene and inputs from inside the plant process."""
    import hashlib
    import json
    from pathlib import Path

    if not supports_assembly(args.engine, args.device):
        raise RuntimeError("Invalid station solver or device")
    step = runtime.mujoco
    if getattr(step, "resident_cuda", False):
        device = str(step.plant.data.qpos.device)
        if step.plant.solver.use_mujoco_cpu or device != str(step.plant.device):
            raise RuntimeError("CUDA plant and solver device mismatch")
    else:
        if bool(step.solver.use_mujoco_cpu) != (args.device == "cpu"):
            raise RuntimeError("SolverMuJoCo device mismatch")
        device = str(step.solver.model.device)
    if device.split(":")[0] != args.device:
        raise RuntimeError("SolverMuJoCo model device mismatch")
    setup = getattr(args, "setup", None) or Setup()
    scene = getattr(args, "assembly", None)
    asset = scene.digest if scene else hashlib.sha256(Path(args.scene).read_bytes()).hexdigest()
    profile = args.profile if setup.vehicle == "standard" else setup.vehicle + "_estimated"
    config = dict(profile=profile, hull=selected.sim_profile, motors=selected.perf_cfg,
                  voltage=selected.active_thruster_voltage)
    digest = hashlib.sha256(json.dumps(config, allow_nan=False, sort_keys=True,
                                       default=lambda value: value.tolist()).encode())
    if profile.startswith("bluerov2_r147"):
        for name in ("model.json", "coefficients.npz"):
            digest.update((Path(__file__).parent/"config"/"r147"/name).read_bytes())
    controller = "direct-force" if setup.direct_force_dt is not None else "t200"
    return dict(engine=args.engine, device=args.device, device_actual=device, profile=profile, controller=controller,
                base_profile=args.profile, cuda_graph=bool(getattr(step, "graph", False)), setup=setup.wire(),
                scene_sha256=asset, profile_sha256=digest.hexdigest(), dt_s=float(runtime.model.opt.timestep),
                hardware=scene.config.hardware if scene else False, thruster_voltage=selected.active_thruster_voltage)


class ToolFeedback:
    """Interlock the station jaws with acknowledged, settled arm setpoints."""

    def __init__(self):
        self.previous = self.target = None
        self.steady = 0
        self.jaw = 1500
        self.last_stamp = -1.

    def observe(self, packet):
        if packet is None or not packet.get("enabled"):
            self.steady, self.previous = 0, None
            return
        last = self.previous
        if last and packet["seq"] <= last["seq"]:
            return
        self.previous = packet
        joints, targets = packet["joints"], packet["targets"]
        if self.target is not None and all(abs(x-y) < .1 for x, y in zip(self.target, targets, strict=True)):
            self.target = None
        steady = (last and self.target is None and len(joints) == len(targets) == 4
                  and all(abs(x-p) < .24 and abs(x-y) < 4
                          for x, p, y in zip(joints, last["joints"], targets, strict=True)))
        self.steady = self.steady + 1 if steady else 0

    def accepts(self, kind, msg, state, fresh):
        joints, pwm = msg.get("joints"), msg["pwm"]
        if not joints and pwm == 1500:
            return True
        if not fresh or not state or state.get("enabled") is not True or msg["stamp"] <= self.last_stamp:
            return False
        if joints:
            return pwm == self.jaw == state.get("pwm") == 1500
        if self.jaw not in (1500, pwm) or state.get("pwm") not in (1500, pwm):
            return False
        return kind != "arm" or self.steady >= 3

    def sent(self, msg):
        self.last_stamp = max(self.last_stamp, msg["stamp"])
        self.jaw = msg["pwm"]
        if msg.get("joints"):
            self.target = tuple(msg["joints"])
            self.steady = 0


# Distinct length and tag from an FCU heartbeat. This never leaves the private socket pair.
TOOL_PACKET = struct.Struct("<4sdH?4d")


def tool_packet(kind, message, stamp):
    """A jaw-only command must leave the servo setpoints alone."""
    pwm, joints = message.get("pwm"), message.get("joints")
    if kind == "none" or type(pwm) is not int or pwm not in (1100, 1500, 1900):
        return None
    move = joints is not None and joints != []
    if move and (kind != "arm" or not isinstance(joints, list) or len(joints) != 4 or
                 any(type(v) not in (int, float) or not -lim <= v <= lim
                     for v, lim in zip(joints, (68, 57, 80, 171)))):
        return None
    angles = [math.radians(v) for v in joints] if move else [0.] * 4
    if move:
        from .subsea.arm_envelope import safe_target
        if not safe_target(angles):
            return None
    return TOOL_PACKET.pack(b"TOOL", stamp, pwm, move, *angles)
