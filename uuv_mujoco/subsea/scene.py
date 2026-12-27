"""Resolve a repeatable loadout and world into one MuJoCo model."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from ..sensor_layout import SensorMount, apply_sensor_layout, parse_sensor_layout, sensor_layout_wire
from . import hardware
from .arm import MOUNTS, add_arm, tool_reach
from .biomes import add_biome
from .pipeline import LEGACY_VALVE, SCALE, VALVE, add_lift, add_pipeline, block, tube
from .vehicle import ROOT, VEHICLES, Hull, add_vehicle, vec

BIOMES = ("farm", "harbor", "wind", "wreck", "reef", "cave")
WORLDS = ("pool", "pipeline", *BIOMES)
TOOLS = ("none", "gripper", "arm")


@dataclass(frozen=True)
class SceneConfig:
    world: str = "pipeline"
    vehicle: str = "heavy"
    tool: str = "arm"
    seed: int = 0
    current: tuple[float, float, float] = (0., 0., 0.)
    dt: float = .002
    cad: bool = True
    hardware: bool | None = None
    precise_jaws: bool | None = None
    sonar: bool = True
    fixture: str = "survey"
    resistance: float = .08
    trim: bool = True
    locked: bool = False
    jaw_contact: bool = True
    start_offset: float = 0.
    dvl: bool = True
    live_instruments: bool = False
    ping360: bool = False
    assembly_version: int = 3
    mount_layout: int = 1
    echo_mount_deg: int | None = None
    pipeline_version: int = 2
    sensor_mounts: tuple[SensorMount, ...] = ()
    valve_start: tuple[float, float, float] | None = None

    def wire(self) -> dict:
        """Keep factory configurations byte-compatible with pre-layout traces."""
        result = vars(self).copy()
        if self.valve_start is None:
            del result["valve_start"]
        if self.sensor_mounts:
            result["sensor_mounts"] = sensor_layout_wire(self.sensor_mounts)
        else:
            del result["sensor_mounts"]
        return result

    @property
    def echo_tilt_deg(self):
        if self.echo_mount_deg is not None:
            return float(self.echo_mount_deg)
        # At ~2 m above the bottom, aim a seabed transect at a point ~5.5 m ahead.
        return 20. if self.world in BIOMES and self.world != "farm" else 5.

    def __post_init__(self):
        if self.valve_start is not None:
            start = np.asarray(self.valve_start, dtype=float)
            if ((self.world, self.vehicle, self.tool, self.fixture, self.pipeline_version)
                    != ("pipeline", "standard", "gripper", "survey", 2) or self.start_offset
                    or start.shape != (3,) or not np.all(start >= (14.18, .05, -3.32))
                    or not np.all(start <= (14.28, .13, -3.20))):
                raise ValueError("Invalid Standard Pipeline gripper start")
            object.__setattr__(self, "valve_start", tuple(map(float, start)))
        mounts = parse_sensor_layout(self.sensor_mounts)
        if mounts:
            enabled = {"dvl": self.dvl, "echo": self.sonar, "ping360": self.ping360}
            if not all(type(flag) is bool for flag in enabled.values()):
                raise ValueError("Use boolean instrument selections with sensor mounts.")
            for mount in mounts:
                if mount.role == "primary" and not enabled.get(mount.kind, True):
                    raise ValueError(f"Enable {mount.kind} or remove its primary mount '{mount.id}'.")
        object.__setattr__(self, "sensor_mounts", mounts)
        if type(self.pipeline_version) is not int or self.pipeline_version not in (1, 2):
            raise ValueError("Unknown pipeline layout")
        if type(self.assembly_version) is not int or self.assembly_version not in (1, 2, 3):
            raise ValueError("Unsupported assembly version")
        if type(self.mount_layout) is not int or self.mount_layout not in (0, 1):
            raise ValueError("Unknown instrument mount layout")
        if self.echo_mount_deg is not None and (not self.sonar or type(self.echo_mount_deg) is not int
                                               or self.echo_mount_deg not in (5, 20)):
            raise ValueError("Only a mounted ECHO may select a 5 or 20 degree tilt")
        if self.precise_jaws is not None and (type(self.precise_jaws) is not bool or
                                              (self.tool == "none" and self.precise_jaws)):
            raise ValueError("Precise contact requires a mounted gripper or arm")
        if self.vehicle not in VEHICLES or self.tool not in TOOLS or self.world not in WORLDS:
            raise ValueError("Unknown map, vehicle or payload")
        if self.ping360 and (not self.live_instruments or self.sonar):
            raise ValueError("Select either Ping360 or ECHO in a live loadout")
        if self.vehicle == "scout" and self.tool != "none":
            raise ValueError("Scout has no manipulation mount. Select --tool none.")
        if self.fixture not in ("survey", "valve", "lift", "inspection"):
            raise ValueError("Unknown fixture")
        if self.fixture in ("inspection", "valve") and (self.world != "pipeline" or self.tool != "arm"):
            raise ValueError("Valve operations require the pipeline world and four-axis arm")
        if self.fixture == "inspection" and not self.sonar:
            raise ValueError("Inspection requires a forward imager")
        if self.locked and self.world != "pipeline":
            raise ValueError("Valve lock requires the pipeline")
        if not self.jaw_contact and self.tool == "none":
            raise ValueError("Disabling jaw contact requires a gripper")
        if self.fixture == "lift" and (self.world != "pool" or self.tool == "none"):
            raise ValueError("Lift requires the pool and a gripper or arm")
        if (len(self.current) != 3 or not np.isfinite(self.current).all()
                or any(abs(v) > 3 for v in self.current)
                or not 0 <= self.resistance <= 100 or not .0001 <= self.dt <= .002
                or not -.25 <= self.start_offset <= .25 or not isinstance(self.seed, int)
                or self.seed < 0 or self.seed > 2**32-1):
            raise ValueError("Invalid water, time step, seed, initial offset or resistance")
        object.__setattr__(self, "current", tuple(self.current))


@dataclass
class Scene:
    config: SceneConfig
    model: mj.MjModel
    hull: Hull
    xml: str
    digest: str
    profile: str | None = None


def _overview(world, name, eye, focus, fov=48):
    direction = np.subtract(focus, eye)
    right = np.cross(direction, (0, 0, 1))
    right = right / np.linalg.norm(right)
    up = np.cross(right, direction)
    up /= np.linalg.norm(up)
    ET.SubElement(world, "camera", name=name, pos=vec(*eye), xyaxes=vec(*right, *up), fovy=str(fov))


def _live_scene(root, base, config, profile):
    """Use the reference integration clock, water and optional registered CAD contacts."""
    from .vehicle import SCENES

    stock = ET.parse(SCENES / "bluerov2_research_pool_scene.xml")
    option = root.find("option")
    option.attrib.update(stock.find("option").attrib, timestep=str(config.dt))
    if config.tool == "none":
        for key in ("iterations", "impratio", "cone"):
            option.attrib.pop(key)
    root.append(stock.find("custom"))
    from ..physics.r147 import PROFILES as R147_PROFILES
    if config.vehicle == "standard" and profile in ("bluerov2_cad", "bluerov2_cad_fine", *R147_PROFILES):
        from ..sim.physics.blue_collision import resolve_cad_scene
        from pathlib import Path

        scene = Path(resolve_cad_scene(SCENES / "bluerov2_research_pool_scene.xml"))
        cad = ET.parse(scene.parent / "bluerov2/vehicle_body.xml")
        for geom in list(base.findall("geom")):
            if geom.get("name", "").startswith(("frame_", "foam_")):
                base.remove(geom)
        for geom in cad.findall("geom"):
            if geom.get("name", "").startswith(("cad_", "foam_")):
                base.append(geom)
    if config.world == "pool":
        world = root.find("worldbody")
        for elem in stock.find("asset"):
            if elem.tag != "include":
                root.find("asset").append(elem)
        for geom in stock.findall("worldbody/geom"):
            world.append(geom)


def build(config: SceneConfig, *, profile=None) -> Scene:
    config = hardware.resolve(config)
    root = ET.Element("mujoco", model=f"subsea_{config.world}_{config.vehicle}")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true", inertiafromgeom="auto")
    ET.SubElement(root, "option", timestep=str(config.dt), integrator="implicitfast", density="0",
                  viscosity="0", gravity="0 0 -9.81", iterations="40", cone="elliptic", impratio="8")
    ET.SubElement(ET.SubElement(root, "default"), "site", size=".002", rgba="0 0 0 0")
    graphics = ET.SubElement(root, "visual")
    ET.SubElement(graphics, "global", offwidth="1920", offheight="1080")
    ET.SubElement(graphics, "map", znear=".00045", zfar="3.2")
    ET.SubElement(graphics, "headlight", ambient=".35 .39 .40", diffuse=".40 .42 .44",
                  specular=".12 .12 .12")
    ET.SubElement(graphics, "quality", shadowsize="1024", offsamples="0")
    ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(root, "actuator")
    ET.SubElement(world, "light", name="surface", pos="1 -4 4", dir=".23 .28 -1",
                  type="directional", diffuse=".55 .56 .54", castshadow="true")
    shortened = config.world == "pipeline" and config.pipeline_version == 2
    scale = SCALE if shortened else 1.
    valve_x = VALVE[0] if shortened else LEGACY_VALVE[0]
    origin = (valve_x - tool_reach("arm") if config.fixture == "valve" else 0., config.start_offset, -3.2)
    if config.valve_start is not None:
        origin = config.valve_start
    live = config.live_instruments and config.assembly_version >= 2
    if live and config.world == "pool" and config.fixture != "lift":
        origin = (-3.25, config.start_offset if config.mount_layout else 0., -2.)
    base, hull = add_vehicle(root, config.vehicle, config.cad, origin, config.sonar,
                             echo_tilt_deg=config.echo_tilt_deg, revision=config.assembly_version)
    updated_mounts = config.assembly_version >= 3 and config.mount_layout == 1
    scout = config.vehicle == "scout"
    if scout and config.assembly_version >= 3:
        from .scout_visual import finish_scout
        finish_scout(root, base, original=not updated_mounts)
    if not config.dvl:
        site = base.find("site[@name='dvl_site']")
        if site is not None:
            base.remove(site)
    if config.live_instruments:
        ping = base.find("site[@name='ping360_site']")
        if ping is not None and not config.ping360:
            base.remove(ping)
        if config.ping360:
            if ping is None:
                position = "-.24 0 .157" if updated_mounts and scout else ".24 0 .141"
                ping = ET.SubElement(base, "site", name="ping360_site", pos=position)
            ET.SubElement(base, "geom", name="live_ping360_housing", type="cylinder",
                          pos=ping.attrib["pos"], size=".035 .026", rgba=".13 .17 .19 1",
                          group="4", mass="0", contype="0", conaffinity="0")
        if config.dvl:
            site = base.find("site[@name='dvl_site']")
            if site is None:
                raise ValueError("No DVL mount for this vehicle")
            ET.SubElement(base, "geom", name="live_dvl_housing", type="cylinder",
                          pos=site.attrib["pos"], size=".035 .018", rgba=".15 .19 .20 1",
                          group="4", mass="0", contype="0", conaffinity="0")
        if updated_mounts:
            from .vehicle import add_payload_mounts
            add_payload_mounts(base, scout=scout)
    if live:
        _live_scene(root, base, config, profile)
    add_arm(root, base, config.tool, legacy_contacts=config.assembly_version < 3)
    if config.tool == "arm" and config.assembly_version >= 3:
        from .arm_visual import finish_arm
        finish_arm(root, base)
    hardware.attach(root, base, config)
    if config.sensor_mounts:
        from ..physics.r147 import PROFILES as R147_PROFILES, check_factory_bar30

        if profile in R147_PROFILES:
            check_factory_bar30(base)
        apply_sensor_layout(base, config.sensor_mounts)
    # Two rigid chase views also move with a rolling or pitching hull.
    _overview(base, "chase", (-1.35, -1.48, .74), (.44, .18, -.08), 42)
    _overview(base, "wrist", (.52, -.43, .105), (.748, 0., -.10), 34)
    if not config.jaw_contact:
        for geom in base.iter("geom"):
            if geom.get("name", "").startswith("jaw_"):
                geom.attrib.update(contype="0", conaffinity="0")
    if config.world != "pool" or not live:
        block(world, "seabed", (10*scale, 0, -5.10), (17*scale, 11, .10), ".55 .49 .37 1")
    if config.world == "pool" and live:
        if config.fixture == "lift":
            _, y, z = MOUNTS[config.tool]
            add_lift(world, tool_reach(config.tool), y, origin[2]+z)
    elif config.world == "pool":
        for sign in (-1, 1):
            block(world, f"tank_end_{sign}", (sign*5., 0, -2.5), (.05, 3, 2.5), ".27 .51 .57 1")
            block(world, f"tank_side_{sign}", (0, sign*3., -2.5), (5., .05, 2.5), ".23 .48 .54 1")
        if config.fixture == "lift":
            _, y, z = MOUNTS[config.tool]
            add_lift(world, tool_reach(config.tool), y, -3.2+z)
        for i, (x, y) in enumerate(((2., -.8), (3.3, .8), (4.35, .8))):
            tube(world, f"piling_target_{i}", (x, y, -5.), (x, y, -2.34), .12, ".68 .38 .08 1")
    elif config.world == "pipeline":
        add_pipeline(world, config.seed, config.resistance, version=config.pipeline_version)
        if config.locked:
            eq = root.find("equality")
            if eq is None:
                eq = ET.SubElement(root, "equality")
            ET.SubElement(eq, "joint", name="valve_lock",
                          joint1="valve", polycoef="0 0 0 0 0", solref=".004 1",
                          solimp=".9999 .9999 .0001")
    else:
        add_biome(world, config.world, config.seed)
    x = origin[0]
    _overview(world, "observer", (x+1.08, -1.34, -2.45), (x+.31, 0, -3.26), 41)
    _overview(world, "overview", (11.*scale, -16.*scale, 10.*scale), (11.*scale, 1., -3.4), 50)
    _overview(world, "valve_cam", (valve_x-.51, -.66, -3.047), (valve_x-.01, 0, -3.31), 37)
    if config.tool != "none":
        tool = base.find(".//body[@name='arm_tool']")
        _overview(tool, "jaw_cam", (.185, -.045, .188), (.258, 0., 0.), 37)
        _overview(tool, "tool_cam", (.310, -.291, .136), (.167, 0., 0.), 38)
    xml = ET.tostring(root, encoding="unicode")
    model = mj.MjModel.from_xml_string(xml)
    normalized = xml
    if config.vehicle == "heavy" and config.assembly_version >= 2 and config.cad:
        stock = root.find("./asset/mesh[@name='bluerov2_body_material_10']")
        normalized = normalized.replace(stock.attrib["file"], "@heavy/stock.stl")
    normalized = normalized.replace(str(hardware.asset_dir()), "@hardware").replace(str(ROOT), "@assets")
    fingerprint = hashlib.sha256(normalized.encode())
    fingerprint_config = config.wire()
    if not shortened:
        fingerprint_config.pop("pipeline_version")
    if config.echo_mount_deg is None:
        fingerprint_config.pop("echo_mount_deg")
    if not updated_mounts:
        fingerprint_config.pop("mount_layout")
    if config.assembly_version == 1:
        fingerprint_config.pop("assembly_version")
    if config.dvl:
        fingerprint_config.pop("dvl")
    if not config.live_instruments:
        fingerprint_config.pop("live_instruments")
    if not config.ping360:
        fingerprint_config.pop("ping360")
    fingerprint.update(json.dumps(fingerprint_config, sort_keys=True).encode())
    for mesh in root.findall("./asset/mesh[@file]"):
        with open(mesh.attrib["file"], "rb") as stream:
            fingerprint.update(hashlib.file_digest(stream, "sha256").digest())
    return Scene(config, model, hull, xml, fingerprint.hexdigest(), profile)
