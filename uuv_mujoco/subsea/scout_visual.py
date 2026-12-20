"""Generic survey hull with a vertical through-tunnel. Dimensions in metres."""
from math import pi, sin, sqrt
from xml.etree import ElementTree as ET

import numpy as np
import trimesh

from .vehicle import RUBBER, vec


def _mesh(root, parent, name, shape, color):
    ET.SubElement(root.find("asset"), "mesh", name=name,
                  vertex=" ".join(vec(*v) for v in shape.vertices),
                  face=" ".join(str(i) for tri in shape.faces for i in tri))
    ET.SubElement(parent, "geom", name=name, type="mesh", mesh=name,
                  rgba=color, group="4", mass="0", contype="0", conaffinity="0")


def _tunnel():
    """Join the pressure sections around a circular vertical opening."""
    radius, hole, end = .115, .060, .18
    # Intersect x² + y² = hole² with the hull y² + z² = radius².
    # Extra samples near the edges keep both circumferences smooth.
    ys = sorted(set(round(hole*sin(i*pi/32), 9) for i in range(-16, 17)) |
                set(round(radius*sin(i*pi/32), 9) for i in range(-16, 17)))
    triangles = []

    def strip(a, b, c, d, flip):
        if flip:
            b, d = d, b
        triangles.extend([(a, b, c), (a, c, d)])

    for side in (-1, 1):
        for lo, hi in zip(ys, ys[1:]):
            x0, x1 = [side*sqrt(max(0., hole**2-y**2)) for y in (lo, hi)]
            z0, z1 = [sqrt(max(0., radius**2-y**2)) for y in (lo, hi)]
            edge = side*end
            for sign in (-1, 1):
                strip((edge, lo, sign*z0), (edge, hi, sign*z1),
                      (x1, hi, sign*z1), (x0, lo, sign*z0), sign != side)
            strip((edge, lo, -z0), (edge, lo, z0), (edge, hi, z1), (edge, hi, -z1), side > 0)
            if lo >= -hole and hi <= hole:
                strip((x0, lo, -z0), (x0, lo, z0), (x1, hi, z1), (x1, hi, -z1), side < 0)
    vertices = np.array(triangles).reshape(-1, 3)
    shape = trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3))
    shape.update_faces(shape.nondegenerate_faces())
    if not shape.is_volume:
        raise ValueError("Scout tunnel must form a closed shell")
    return shape


def finish_scout(root, base, *, original=False):
    if not original:
        # Bring the nose cap outside the rounded hull to avoid interleaved faces.
        cap = base.find("geom[@name='nose_port']")
        cap.set("pos", ".686 0 0")
        cap.set("size", ".119 .119 .119")
        collar = base.find("geom[@name='section_5']")
        collar.set("size", ".122 .024")
        # Place optional brackets on intact pressure sections away from the tunnel.
        base.find("site[@name='dvl_site']").set("pos", ".24 0 -.143")
    for sign in (-1, 1):
        base.find(f"geom[@name='scout_bore_side_{sign}']").set("group", "3")
    _mesh(root, base, "scout_tunnel", _tunnel(), ".92 .53 .026 1")
    # Duct sleeves are visual only. Keep the separate sparse contact proxies.
    for name in ("port", "starboard", "dive"):
        duct = base.find(f"body[@name='scout_duct_{name}']")
        for geom in list(duct.findall("geom")):
            if "_duct_" in geom.get("name"):
                duct.remove(geom)
        shape = trimesh.creation.annulus(.0455, .050, height=.104, sections=40)
        _mesh(root, duct, f"scout_{name}_sleeve", shape, RUBBER)
