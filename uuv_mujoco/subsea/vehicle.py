"""Compose a free vehicle from named, body-mounted force actuators."""
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ..physics.thruster_mapping import BLUEROV2_SERVO_MAP

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "scenes"
VEHICLES = ("standard", "heavy", "scout")
GOLD = ".99 .63 .075 1"
STEEL = ".39 .46 .49 1"
RUBBER = ".065 .093 .109 1"
WHITE = ".81 .86 .87 1"


def vec(*args):
    return " ".join(f"{v:.9g}" for v in args)


def visual(body, name, kind, pos, size, color, *, rpy=(0, 0, 0)):
    """A painted non-contact shape, invisible to the vehicle's own sonar."""
    return ET.SubElement(body, "geom", name=name, type=kind, pos=vec(*pos), size=vec(*size),
                         rgba=color, euler=vec(*rpy), group="4", contype="0", conaffinity="0",
                         mass="0")


@dataclass(frozen=True)
class Hull:
    """Propulsion and drag assumptions are separate from visual assets."""
    motors: tuple[str, ...]
    linear: tuple[float, ...]
    quadratic: tuple[float, ...]
    axes: tuple[int, ...]
    max_force: float


def _blue(root, base, name, cad, revision):
    import json

    source = ET.parse(SCENES / "bluerov2_research_pool_scene.xml")
    base.extend(ET.parse(SCENES / "bluerov2/vehicle_body.xml").getroot())
    actuators = root.find("actuator")
    actuators.extend(source.find("actuator"))
    if cad:
        assets = ET.parse(SCENES / "bluerov2/visual_assets.xml").getroot()
        for mesh in assets.findall("mesh"):
            mesh.set("file", str((SCENES / mesh.attrib["file"]).resolve()))
        if name == "heavy" and revision >= 2:
            from .heavy_cad import filtered_stock
            stock = assets.find("mesh[@name='bluerov2_body_material_10']")
            stock.set("file", str(filtered_stock(stock.get("file"))))
        root.find("asset").extend(assets)
        base.extend(ET.parse(SCENES / "bluerov2/hull_visuals.xml").getroot())
    else:
        for body in base.findall("body"):
            base.remove(body)
        for geom in base.findall("geom"):
            key = geom.get("name")
            geom.set("rgba", GOLD if key.startswith("foam") else STEEL if "enclosure" in key else RUBBER)
        for sign in (-1, 1):
            visual(base, f"rail_{sign}", "box", (0, sign * .148, -.122),
                   (.226, .022, .014), STEEL)
    motors: list[str] = list(BLUEROV2_SERVO_MAP)
    if name == "heavy":
        base.find("inertial").attrib.update(mass="11.8", diaginertia=".149 .242 .316")
        for prefix, x in (("r", -.120), ("f", .120)):
            for side, y in (("r", -.218), ("l", .218)):
                key = f"ver_{side}{prefix}"
                pos = vec(x, y, .079)
                if prefix == "f":
                    base.find(f"site[@name='thr_{key}']").set("pos", pos)
                    rotor = base.find(f"body[@name='prop_{key}']")
                    if rotor is not None:
                        rotor.set("pos", pos)
                else:
                    motors.append(key)
                    ET.SubElement(base, "site", name="thr_" + key, pos=pos)
                    ET.SubElement(actuators, "motor", name=key, site="thr_" + key,
                                  gear="0 0 -1 0 0 0", ctrlrange="-1200 1200")
        _heavy_structure(base, revision)
    if not cad or name == "heavy":
        for key in motors:
            if cad and not key.startswith("ver"):
                continue
            site = base.find(f"site[@name='thr_{key}']")
            motor = actuators.find(f"motor[@name='{key}']")
            pos = np.fromstring(site.get("pos"), sep=" ")
            axis = np.fromstring(motor.get("gear"), sep=" ")[:3]
            if name == "heavy" and key.startswith("ver"):
                _heavy_shroud(base, key, pos, cad_rotor=cad and key.endswith("f"))
            else:
                _shroud(base, key, pos, axis)
    for geom in base.iter("geom"):
        geom.set("group", "4")
    # Preserve the existing Standard drag prior. Heavy scaling is a declared assumption.
    prior = json.loads((ROOT / "config/sim_profiles_bluerov2.json").read_text())["bluerov2_standard"]
    def drag(term):
        values = prior[f"{term}_damping_linear"] + prior[f"{term}_damping_angular"]
        return tuple(v * (1.16 if name == "heavy" else 1.) for v in values)
    axes = (0, 1, 2, 3, 4, 5) if name == "heavy" else (0, 1, 2, 3, 5)
    return Hull(tuple(motors), drag("linear"), drag("quadratic"), axes, 35.)


def _heavy_structure(base, revision):
    """Approximate outboard guards and the foam replacing the original ducts."""
    if revision >= 2:
        for sign in (-1, 1):
            visual(base, f"heavy_float_{sign}", "ellipsoid", (.001, sign * .1105, .091),
                   (.052, .0435, .03), ".15 .6 .815686 1")
            if revision >= 3:
                # Approximate the tapered perimeter without blocking the two rotors.
                edges = (("inner", 0., .173, .066, 0.),
                         ("rear", -.184, .226, .063, 1.04),
                         ("front", .181, .226, .060, -1.15),
                         ("-0.12", -.120, .281, .037, 0.),
                         ("bridge", -.003, .281, .084, 0.),
                         ("0.12", .120, .281, .040, 0.))
                for label, x, y, half, angle in edges:
                    guard = visual(base, f"heavy_guard_{sign}_{label}", "box",
                                   (x, sign*y, .0548), (half, .006, .00635), RUBBER,
                                   rpy=(0, 0, sign*angle))
                    guard.set("contype", "1")
                    guard.set("conaffinity", "1")
                continue
            # Preserve the exact revision 2 MJCF for replay.
            for x in (-.215, .195):
                visual(base, f"heavy_guard_cross_{sign}_{x}", "box",
                       (x, sign * .226, .0548), (.006, .053, .00635), RUBBER)
            visual(base, f"heavy_guard_inner_{sign}", "box",
                   (-.01, sign * .170, .0548), (.205, .006, .00635), RUBBER)
            # A narrow outboard edge leaves the four vertical propeller openings clear.
            for x in (-.12, .12):
                guard = visual(base, f"heavy_guard_{sign}_{x}", "box",
                               (x, sign * .281, .0548), (.08, .006, .00635), RUBBER)
                guard.set("contype", "1")
                guard.set("conaffinity", "1")
        return
    for sign in (-1, 1):
        visual(base, f"heavy_float_{sign}", "ellipsoid", (0, sign * .112, .105),
               (.052, .044, .052), GOLD)
        for z in (-.015, .105):
            guard = visual(base, f"heavy_guard_{sign}_{z}", "box",
                           (0, sign * .281, z), (.217, .006, .008), RUBBER)
            guard.set("contype", "1")
            guard.set("conaffinity", "1")
        for x in (-.21, .21):
            guard = visual(base, f"heavy_guard_end_{sign}_{x}", "box",
                           (x, sign * .281, .045), (.008, .006, .068), RUBBER)
            guard.set("contype", "1")
            guard.set("conaffinity", "1")
        for x in (-.12, .12):
            visual(base, f"heavy_mount_{sign}_{x}", "box",
                   (x, sign * .181, .035), (.02, .025, .012), STEEL)


def _heavy_shroud(base, key, pos, *, cad_rotor=False):
    """Open T200-sized duct built from ribs, rims and a small hub."""
    radius = .048
    segments = 16

    def segment(label, a, b, width, color):
        ET.SubElement(base, "geom", name=f"{key}_{label}", type="capsule",
                      fromto=vec(*a, *b), size=vec(width), rgba=color,
                      group="4", contype="0", conaffinity="0", mass="0")

    for i in range(segments):
        a = 2 * np.pi * i / segments
        b = 2 * np.pi * (i + 1) / segments
        for z in (-.052, .052):
            p = pos + (radius * np.cos(a), radius * np.sin(a), z)
            q = pos + (radius * np.cos(b), radius * np.sin(b), z)
            segment(f"rim_{i}_{z}", p, q, .003, STEEL)
        p = pos + (radius * np.cos(a), radius * np.sin(a), -.05)
        q = pos + (radius * np.cos(a), radius * np.sin(a), .05)
        segment(f"duct_{i}", p, q, .0035, RUBBER)
    visual(base, f"{key}_hub", "cylinder", pos, (.013, .025), RUBBER)
    if not cad_rotor:
        for i in range(3):
            a = 2 * np.pi * i / 3
            p = pos + (.015 * np.cos(a), .015 * np.sin(a), 0)
            q = pos + (.039 * np.cos(a + .35), .039 * np.sin(a + .35), 0)
            segment(f"blade_{i}", p, q, .006, RUBBER)
    for i in (-1, 0, 1):
        y = i * .021
        span = np.sqrt(radius * radius - y * y)
        segment(f"grille_{i}", pos + (-span, y, .054),
                pos + (span, y, .054), .0015, STEEL)


def _shroud(base, key, pos, axis):
    pitch = np.arccos(np.clip(axis[2], -1., 1.))
    yaw = np.arctan2(axis[1], axis[0])
    for i, (length, radius, offset, color) in enumerate((
        (.033, .046, 0., RUBBER), (.004, .048, .03, STEEL),
        (.004, .048, -.03, STEEL), (.038, .018, 0., RUBBER),
    )):
        geom = visual(base, f"{key}_nozzle_{i}", "cylinder", pos + axis * offset,
                      (radius, length), color)
        geom.attrib.pop("euler")
        geom.set("zaxis", vec(np.cos(yaw)*np.sin(pitch), np.sin(yaw)*np.sin(pitch), np.cos(pitch)))

def _scout(root, base, revision):
    """Generic survey AUV, with SPARUS II envelope and assumed drive and drag."""
    ET.SubElement(base, "freejoint", name="world_joint")
    ET.SubElement(base, "inertial", pos="0 0 0", mass="52", diaginertia=".43 9.5 9.5")
    legacy = revision == 1
    if legacy:
        ET.SubElement(base, "geom", name="scout_hull", type="capsule", size=".115 .685",
                      euler="0 1.57079633 0", rgba=".92 .53 .026 1", group="4")
    else:
        # Separate nose and tail leave a vertical thruster bore at the centre.
        for side in (-1, 1):
            ET.SubElement(base, "geom", name=f"scout_hull_{side}", type="capsule",
                          pos=vec(side*.4325, 0, 0), size=".115 .2525",
                          euler="0 1.57079633 0", rgba=".92 .53 .026 1", group="4")
        for side in (-1, 1):
            ET.SubElement(base, "geom", name=f"scout_bore_side_{side}", type="box",
                          pos=vec(0, side*.09, 0), size=".115 .025 .075",
                          rgba=".92 .53 .026 1", group="4")
        ET.SubElement(base, "site", name="cob_site", pos="0 0 0")
        ET.SubElement(base, "site", name="base_link_origin_site", pos="0 0 0")
    for i, x in enumerate((-.64, -.52, -.19, .18, .45, .66)):
        visual(base, f"section_{i}", "cylinder", (x, 0, 0), (.117, .028 if i in (1, 3) else .009),
               RUBBER if i in (1, 3) else STEEL, rpy=(0, np.pi / 2, 0))
    visual(base, "keel", "box", (-.48, 0, .128), (.12, .012, .053), RUBBER)
    visual(base, "nose_port", "ellipsoid", (.724, 0, 0), (.081, .095, .095), RUBBER)
    span = .14 if revision >= 3 else .205
    visual(base, "outrigger", "box", (-.59, 0, 0), (.067, span, .013), STEEL)
    if revision >= 3:
        for sign in (-1, 1):
            visual(base, f"bore_strut_{sign}", "box", (0, sign*.057, 0), (.01, .01, .006), STEEL)
    motors = ("port", "starboard", "dive")
    for name, loc, axis in zip(motors, ((-.63, .189, 0), (-.63, -.189, 0), (0, 0, 0)),
                               ((1., 0, 0), (1., 0, 0), (0, 0, 1.))):
        ET.SubElement(base, "site", name="thr_" + name, pos=vec(*loc))
        ET.SubElement(root.find("actuator"), "motor", name=name, site="thr_" + name,
                      gear=vec(*axis, 0, 0, 0), ctrlrange="-40 40")
        if legacy:
            _shroud(base, name, np.array(loc), np.array(axis))
        else:
            duct = ET.SubElement(base, 'body', name='scout_duct_' + name,
                                 pos=vec(*loc), zaxis=vec(*axis))
            _heavy_shroud(duct, 'scout_' + name, np.zeros(3))
    ET.SubElement(base, "site", name="dvl_site", pos="0 0 -.12" if legacy else ".24 0 -.133", quat="0 1 0 0")
    ET.SubElement(base, "site", name="imu_site")
    ET.SubElement(base, "site", name="bar30_site", pos=".12 0 .04")
    return Hull(motors, (3., 22., 24., .4, 2., 2.), (9., 130., 140., .7, 20., 25.), (0, 2, 5), 32.)


def add_payload_mounts(base, *, scout):
    """Fit shoulders from the local hull surface to each installed housing."""
    for key, half, sign in (("ping360", .026, 1), ("dvl", .018, -1)):
        geom = base.find(f"geom[@name='live_{key}_housing']")
        if geom is None:
            continue
        x, y, z = np.fromstring(geom.get("pos"), sep=" ")
        face = abs(z) - half
        surface = .115 if scout else (.130 if sign > 0 else .113)
        # The foot seats slightly below the curved surface.
        visual(base, f"{key}_foot", "box", (x, y, sign*(surface-.001)),
               (.034, .018, .005), RUBBER)
        length = face - surface - .004
        visual(base, f"{key}_post", "cylinder", (x, y, sign*(face-length/2)),
               (.017, length/2), STEEL)
        visual(base, f"{key}_flange", "cylinder", (x, y, sign*(face-.002)),
               (.029, .002), RUBBER)


def add_vehicle(root, name, cad, pos, sonar=True, *, echo_tilt_deg=5., legacy_heavy=False, revision=3):
    base = ET.SubElement(root.find("worldbody"), "body", name="base_link", pos=vec(*pos))
    if name not in VEHICLES:
        raise ValueError(f"Unknown vehicle {name!r}")
    blue = name != "scout"
    if legacy_heavy:
        revision = 1
    hull = _blue(root, base, name, cad, revision) if blue else _scout(root, base, revision)
    nose = .245 if blue else .817
    z = .064 if blue else .018
    # The housing and payload trim are represented by the loadout, not a second free body.
    if sonar:
        mount = nose - .056
        height = .193 if blue else .148
        tilt = (0, np.deg2rad(echo_tilt_deg), 0)
        # Rotate the face and the acoustic origin together about the mounting
        # centre, relative to the nominal five-degree structure installation.
        delta = np.deg2rad(echo_tilt_deg - 5.)
        def face(distance):
            return (mount + distance*np.cos(delta) - .005*np.sin(delta), 0,
                    height - distance*np.sin(delta) - .005*np.cos(delta))

        visual(base, "echo_array", "box", (mount, 0, height), (.050, .075, .021), RUBBER, rpy=tilt)
        visual(base, "echo_window", "box", face(.05), (.002, .07, .016), STEEL, rpy=tilt)
        visual(base, "echo_bracket", "box", (mount-.023, 0, height-.042),
               (.011, .058, .035), RUBBER)
        ET.SubElement(base, "site", name="echo_site", pos=vec(*face(.052)), euler=vec(*tilt))
    # MuJoCo's camera looks along local -Z. Here the optical axis is 10 degrees down from +X.
    a = np.deg2rad(10)
    ET.SubElement(base, "camera", name="subsea_cam", pos=vec(nose+.01, 0, z),
                  xyaxes=vec(0, -1, 0, np.sin(a), 0, np.cos(a)), fovy="50.53")
    for label, side in (("left", 1), ("right", -1)):
        y = (.15 if blue else .083)*side
        pos = np.array([nose+.012, y, z])
        direction = np.array([np.cos(a), 0., -np.sin(a)])
        visual(base, "lamp_body_" + label, "cylinder", pos - .041*direction, (.0185, .037),
               STEEL, rpy=(0, np.pi/2 + a, 0))
        visual(base, "lamp_lens_" + label, "cylinder", pos - .003*direction, (.017, .002),
               ".99 .98 .87 1", rpy=(0, np.pi/2 + a, 0))
        ET.SubElement(base, "site", name="lamp_" + label, pos=vec(*pos),
                      euler=vec(0, a, 0))
    return base, hull
