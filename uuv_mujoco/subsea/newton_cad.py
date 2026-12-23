"""Import the Blue Robotics Newton R3 assembly and its separate mounting clamp.

Read the vendor STL in millimetres. Keep jaw triangles in their own bore frames,
not in a convex hull or in the static housing. The two mounting archives do not
supply a common vehicle transform.
"""
import hashlib
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from .arm import PIVOT_X
from .cad_mesh import split_solids
from .vehicle import vec


def _parts(archive, checksum, member):
    import trimesh

    with Path(archive).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError(f"Unrecognized revision of {member}")
    with ZipFile(archive) as z:
        path, = (n for n in z.namelist() if n.endswith(member))
        model = trimesh.load_mesh(BytesIO(z.read(path)), file_type="stl")
    parts = split_solids(model)
    if not all(m.is_watertight for m in parts):
        raise ValueError("Incomplete CAD solids")
    return parts


def prepare_newton(archive, directory, *, mount_archive):
    """Convert the two pinned manufacturer archives into metre-scale rigid pieces."""
    import trimesh

    from ..viser_scene import compact_mesh

    gripper = _parts(archive, "d7ca1fc9adcca9dc0c63baa9b2548327f9e96fe3405743a905b68e909f444f05",
                     "NEWTON-GRIPPER-ASSEM-R3-PUBLIC.STL")
    mount = _parts(mount_archive, "0d5598ae7790e6c84ba6ed3d41644005bfb061e15ce55568a03a362f7f7f6053",
                   "NEWTON-MOUNT-ASM-X2A.STL")
    if len(gripper) != 24 or len(mount) != 4:
        raise ValueError("Unexpected gripper assembly")
    # Classify the connected solids from this exact STL revision, independent
    # of the order returned by a mesh library. Only thread detail is reduced.
    names = {3248: "left", 3952: "right", 33100: "screws", 27866: "screws",
             1996: "pusher", 532: "pusher", 2964: "fork", 3272: "body",
             3888: "cap", 12480: "seals", 24448: "bushing", 23506: "gland",
             4964: "gland", 19032: "seals"}
    groups = defaultdict(list)
    for part in gripper:
        # +Z of the assembly is forward, +X port, +Y up. Subtract the
        # measured cross-pin plane before adding our tool-frame offset.
        xyz = (part.vertices[:, [2, 0, 1]] - [236.782, 28.525, 27.528]) * .001
        x = float(np.mean(part.bounds[:, 0]))
        if len(part.faces) == 13064:
            name = "slide_pin" if abs(x - 28.525) < .5 else "pivot"
        else:
            name = names[len(part.faces)]
        if name in ("left", "right"):
            xyz[:, 1] -= .020 if name == "left" else -.020
        else:
            xyz[:, 0] += PIVOT_X
        faces = part.faces
        if len(faces) > 12000:
            xyz, faces = compact_mesh(xyz * 8, faces)
            xyz = xyz / 8
        groups[name].append(trimesh.Trimesh(vertices=xyz, faces=faces, process=False))
    for part in mount:
        name = "knob" if len(part.faces) == 21692 else "clamp"
        xyz = (part.vertices[:, [2, 0, 1]] - [13.522, 42.922, 26.886]) * .001
        groups[name].append(trimesh.Trimesh(vertices=xyz, faces=part.faces, process=False))
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    for name, components in groups.items():
        trimesh.util.concatenate(components).export(destination / f"{name}.stl")
    return {key: len(value) for key, value in groups.items()}


def apply_newton(root, base, directory, kind):
    """Attach the actual CAD to the solver's rigid bodies, leaving loads unchanged."""
    directory = Path(directory)
    assets = root.find("asset")
    tool = base.find(".//body[@name='arm_tool']")
    piston = tool.find("./body[@name='arm_piston']")
    dark, jaw = ".092 .107 .117 1", ".135 .155 .157 1"
    metal, blue = ".62 .66 .68 1", ".055 .38 .64 1"

    def mesh(body, key, tint, offset=0.):
        label = "newton_" + key
        ET.SubElement(assets, "mesh", name=label, file=str(directory / f"{key}.stl"))
        ET.SubElement(body, "geom", name=label, type="mesh", mesh=label,
                      pos=vec(offset, 0, 0), rgba=tint, group="4",
                      mass="0", contype="0", conaffinity="0")

    # Group 3 is the invisible physical/acoustic envelope. Alpha remains
    # nonzero so the ray caster can hit it in all render modes.
    for body in tool.iter("body"):
        for geom in body.findall("geom"):
            geom.set("group", "3")
    for key in ("body", "cap", "fork", "seals", "gland"):
        mesh(tool, key, dark)
    for key in ("pivot", "screws", "bushing"):
        mesh(tool, key, metal)
    for key in ("slide_pin", "pusher"):
        mesh(piston, key, metal)
    for name in ("left", "right"):
        mesh(tool.find(f"body[@name='jaw_{name}']"), name, jaw)
    if kind == "gripper":
        base.find(".//geom[@name='arm_mount_geom']").set("group", "3")
        mesh(tool, "clamp", dark, .065)
        mesh(tool, "knob", blue, .065)
