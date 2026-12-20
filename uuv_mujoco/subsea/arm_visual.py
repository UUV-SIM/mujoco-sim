"""Visual fittings for the generic four-axis mount. Dimensions below are mm.

The hinge frames, dynamic masses and collision primitives stay on the original
links. The R3 gripper and its pivot, stroke and cable gland use their own CAD.
"""
from math import cos, pi, sin
from xml.etree import ElementTree as ET

import trimesh

from .vehicle import vec

BLACK = ".066 .085 .099 1"
GRAPHITE = ".145 .194 .22 1"
ALLOY = ".55 .62 .65 1"
GOLD = ".94 .57 .082 1"
BRONZE = ".63 .31 .04 1"
BLUE = ".055 .54 .74 1"


def _mm(values):
    return vec(*(x * .001 for x in values))


def _part(body, name, shape, pos, size, color, axis=(0, 0, 1)):
    ET.SubElement(body, "geom", name=body.get("name") + "_" + name, type=shape,
                  pos=_mm(pos), size=_mm(size), zaxis=vec(*axis), rgba=color,
                  mass="0", contype="0", conaffinity="0", group="4")


def _plate(body, mesh, side, offset, color, label):
    ET.SubElement(body, "geom", type="mesh", mesh=mesh,
                  name=f"{body.get('name')}_{label}_{side}", pos=_mm((0, side*offset, 0)),
                  rgba=color, mass="0", contype="0", conaffinity="0", group="4")


def _extrude(asset, name, contour, thickness):
    # Convex cheeks use a single hull with bevels rather than a stack of boxes.
    points = [(x, y, z) for y in (-thickness/2, thickness/2) for x, z in contour]
    ET.SubElement(asset, "mesh", name=name, vertex=" ".join(map(_mm, points)))


def _sleeve(assets, body, label, x, inner, outer, length, color):
    # A hollow wrist leaves the R3 cable gland and pressure tube unobstructed.
    ring = trimesh.creation.annulus(inner, outer, height=length, sections=40)
    key = "arm_roll_" + label
    ET.SubElement(assets, "mesh", name=key, vertex=" ".join(map(_mm, ring.vertices)),
                  face=" ".join(str(v) for tri in ring.faces for v in tri))
    ET.SubElement(body, "geom", name=key, type="mesh", mesh=key, pos=_mm((x, 0, 0)),
                  zaxis="1 0 0", rgba=color, mass="0", contype="0", conaffinity="0", group="4")


def _bearing(body, axis):
    # The stepped gland, retaining ring and socket heads share the hinge axis.
    def along(distance):
        return tuple(distance * v for v in axis)

    yaw = axis[2] == 1
    if yaw:
        _part(body, "case", "cylinder", (0, 0, 4.5), (23, 12.5), GRAPHITE, axis)
    else:
        _part(body, "case", "cylinder", (0, 0, 0), (23, 17), GRAPHITE, axis)
    u, v = axis[1:] + axis[:1], axis[2:] + axis[:2]
    for s in ((1,) if yaw else (-1, 1)):
        for label, offset, radius, half, color in (
                ("rim", 18, 23, 1, BLACK), ("carrier", 20, 21, 1, GOLD),
                ("ring", 21.75, 16.8, .75, ALLOY), ("seal", 23, 14, .5, BLACK),
                ("cover", 23.9, 11, .4, GRAPHITE), ("hub", 24.8, 5, .5, ALLOY)):
            _part(body, f"{label}_{s}", "cylinder", along(s*offset), (radius, half), color, axis)
        for j in range(6):
            a = 2*pi*j/6
            pos = tuple(t+18.55*(cos(a)*b+sin(a)*c) for t,b,c in zip(along(s*21.55), u, v))
            _part(body, f"screw_{s}_{j}", "cylinder", pos, (1.45, .55), BLACK, axis)


def finish_arm(root, base):
    """Register replaceable covers on the individual moving bodies."""
    assets = root.find("asset")
    _extrude(assets, "arm_cheek", [(7, -9), (21, -16), (75, -13), (93, -7),
                                   (93, 7), (75, 13), (21, 16), (7, 9)], 4)
    _extrude(assets, "arm_recess", [(23, -7), (69, -6), (79, 0),
                                    (69, 6), (23, 7), (17, 0)], 1)
    _extrude(assets, "arm_web", [(27, -3), (65, -2), (69, 0),
                                 (65, 2), (27, 3), (24, 0)], .6)
    mount = base.find("body[@name='arm_mount']")
    for geom in list(mount.findall("geom")):
        if geom.get("name") == "arm_mount_geom":
            geom.set("group", "3")
        else:
            mount.remove(geom)
    for s in (-1, 1):
        _part(mount, f"shoe_{s}", "box", (-55, s*43, -19), (80, 10, 5), GRAPHITE)
        _part(mount, f"ear_{s}", "box", (-8, s*32, -9), (21, 7, 9), BLACK)
        # The underside of the stock deck is about 113 mm below base_link.
        _part(mount, f"pad_{s}", "box", (-101, s*43, -11), (13, 8, 3), BLACK)
        for x in (-108, -95, -34, 13):
            _part(mount, f"anchor_{s}_{x}", "cylinder", (x, s*43, -26), (4, 2), ALLOY)
    _part(mount, "saddle", "box", (-3, 0, -23), (33, 53, 4), BLACK)
    _part(mount, "slew_base", "cylinder", (0, 0, -16), (30, 6), GRAPHITE)
    _part(mount, "race", "cylinder", (0, 0, -9), (30, 1), ALLOY)
    for name, axis in (("yaw", (0, 0, 1)), ("shoulder", (0, 1, 0)),
                       ("elbow", (0, 1, 0)), ("roll", (1, 0, 0))):
        link = base.find(f".//body[@name='arm_{name}']")
        for geom in list(link.findall("geom")):
            if geom.get("mass") == "0":
                link.remove(geom)
            else:
                geom.set("group", "3")
        if name == "roll":
            # The lead exits behind the gripper. Retain an open space around
            # the cable gland and grip the cylindrical barrel ahead of it.
            for args in (
                    ("drive", -7, 16, 24, 32, GRAPHITE), ("seal", 10, 16, 23, 2, BLACK),
                    ("output", 13, 16, 24, 4, ALLOY), ("clamp", 39, 21, 24, 10, GRAPHITE),
                    ("band", 39, 24, 24.4, 4, BLUE)):
                _sleeve(assets, link, *args)
            for s in (-1, 1):
                _part(link, f"lug_{s}", "box", (25, 0, s*22.5), (11, 8, 1.5), GOLD)
                _part(link, f"lock_{s}", "cylinder", (34, 0, s*25), (2.8, 1), ALLOY)
            continue
        _bearing(link, axis)
        _part(link, "spar", "cylinder", (50, 0, 0), (13.5, 32), GRAPHITE, (1, 0, 0))
        for s in (-1, 1):
            _plate(link, "arm_cheek", s, 13, GOLD, "cheek")
            _plate(link, "arm_recess", s, 15.05, BRONZE, "pocket")
            _plate(link, "arm_web", s, 15.6, BLACK, "web")
            for x in (23, 75):
                _part(link, f"pin_{s}_{x}", "cylinder", (x, s*15.9, 0), (2.35, .9), ALLOY, (0, 1, 0))
        _part(link, "conduit", "capsule", (50, 0, 14), (3.1, 32), BLACK, (1, 0, 0))
        for x in (29, 71):
            _part(link, f"ferrule_{x}", "cylinder", (x, 0, 14), (3.7, 3), ALLOY, (1, 0, 0))
