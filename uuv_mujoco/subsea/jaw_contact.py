"""Build small convex contact pieces from the manufacturer's serrated jaw sections.

MuJoCo takes the convex hull of a mesh for contact. A single hull would seal
both the serrations and the opening in a Newton jaw. These two layers retain
the stepped mating tips. All profile operations run once during CAD preparation.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np


def _contours(mesh, z_mm):
    import cv2
    from trimesh.intersections import mesh_plane

    edges = mesh_plane(mesh, [0., 0., 1.], [0., 0., z_mm / 1000])[:, :, :2] * 1000
    # The STL is manifold. Each section node must have exactly two neighbors.
    vertices, ids = np.unique(np.round(edges.reshape(-1, 2), 6), axis=0, return_inverse=True)
    adjacent = defaultdict(list)
    for a, b in ids.reshape(-1, 2):
        if a != b:
            adjacent[a].append(b)
            adjacent[b].append(a)
    if any(len(v) != 2 for v in adjacent.values()):
        raise ValueError("Newton section contains an open or non-manifold edge")
    loops = []
    while adjacent:
        start = i = next(iter(adjacent))
        loop = []
        while True:
            loop.append(i)
            a, b = adjacent.pop(i)
            i = a if a in adjacent else b
            if i == start or i not in adjacent:
                break
        poly = vertices[loop].astype(np.float32)
        # 0.06 mm section tolerance leaves the teeth and internal openings.
        poly = cv2.approxPolyDP(poly, .06, True).reshape(-1, 2)
        if len(poly) >= 3:
            loops.append(poly)
    return loops


def _triangulate(loops):
    """Enforce every boundary segment before applying the even-odd fill rule."""
    import cv2
    from scipy.spatial import Delaunay

    border = np.concatenate([np.stack((p, np.roll(p, 1, axis=0)), axis=1) for p in loops])
    for _ in range(18):
        vertices, indices = np.unique(border.reshape(-1, 2), axis=0, return_inverse=True)
        cells = Delaunay(vertices).simplices
        edges = {tuple(sorted((a, b))) for face in cells for a, b in zip(face, np.roll(face, 1))}
        missing = np.array([tuple(sorted(e)) not in edges for e in indices.reshape(-1, 2)])
        if not missing.any():
            break
        a, b = border[missing].transpose(1, 0, 2)
        middle = (a+b)*.5
        border = np.concatenate((border[~missing], np.stack((a, middle), 1),
                                 np.stack((middle, b), 1)))
    else:
        raise ValueError("Could not reconstruct CAD section boundaries")
    faces = []
    for tri in cells:
        point = tuple(map(float, vertices[tri].mean(axis=0)))
        if sum(cv2.pointPolygonTest(p, point, False) >= 0 for p in loops) % 2:
            faces.append(tuple(map(int, tri)))
    return vertices, faces


def _partition(loops):
    """Join adjacent triangles only when the join remains convex, including holes."""
    import cv2

    vertices, faces = _triangulate(loops)
    active = dict(enumerate(faces))
    while True:
        owners = {}
        joined = set()
        for i, face in list(active.items()):
            if i in joined:
                continue
            for a, b in zip(face, (*face[1:], face[0])):
                k = tuple(sorted((a, b)))
                if k not in owners:
                    owners[k] = i
                    continue
                j = owners[k]
                if j in joined:
                    continue
                other = active[j]
                points = list(dict.fromkeys((*face, *other)))
                xy = vertices[points]
                hull = cv2.convexHull(xy, returnPoints=False).ravel()
                delta = (cv2.contourArea(xy[hull]) - cv2.contourArea(vertices[list(face)])
                         - cv2.contourArea(vertices[list(other)]))
                if delta <= 1e-5:
                    # The merged polygon inherits the outer hull winding.
                    active[i] = tuple(points[k] for k in hull)
                    del active[j]
                    joined.update((i, j))
                    break
        if not joined:
            break
    return [vertices[list(face)] for face in active.values()]


def prepare_contacts(directory):
    """Save local convex prisms and cross-sectional error estimates, in millimetres."""
    import cv2
    import trimesh

    profiles = {}
    for name, step in (("left", 2.50), ("right", 2.80)):
        mesh = trimesh.load_mesh(directory / (name + ".stl"))
        layers = []
        for z, limits in ((0., [(-step, step)]), (5., [(-7.5, -step), (step, 7.5)])):
            loops = _contours(mesh, z)
            shapes = _partition(loops)
            if len(loops) < 2 or not shapes:
                raise ValueError("Missing Newton grip surface or window")
            layers.append({"z_mm": z, "intervals_mm": limits,
                               "area_mm2": sum(cv2.contourArea(p) for p in shapes),
                               "polygons_mm": [p.round(6).tolist() for p in shapes]})
        profiles[name] = layers
    (directory / "contact.json").write_text(json.dumps(profiles, separators=(",", ":")) + "\n")
    return profiles

def apply_contacts(root, base, directory):
    """Replace only the finger colliders. Keep the inertial and joint frames."""
    from xml.etree import ElementTree as ET

    profiles = json.loads((directory / "contact.json").read_text())
    assets = root.find("asset")
    for side in ("left", "right"):
        prefix = f"jaw_{side}"
        body = base.find(f".//body[@name='{prefix}']")
        for geom in body.findall("geom"):
            if geom.get("name", "").startswith(prefix):
                body.remove(geom)
        index = 0
        for layer in profiles[side]:
            for lo, hi in layer["intervals_mm"]:
                for polygon in layer["polygons_mm"]:
                    xy = np.asarray(polygon, dtype=float)
                    vertices = np.vstack([np.column_stack((xy, np.full(len(xy), z)))
                                          for z in (lo, hi)]) * .001
                    name = prefix + "_finger" + (f"_{index}" if index else "")
                    ET.SubElement(assets, "mesh", name=name, inertia="convex",
                                  vertex=" ".join(f"{x:.9g}" for x in vertices.ravel()))
                    ET.SubElement(body, "geom", name=name, mesh=name, type="mesh", mass="0",
                                  group="3", contype="2", conaffinity="1",
                                  friction="1.6 .006 .0005", condim="4",
                                  solref=".004 1", solimp=".99 .999 .0005")
                    index += 1
        if index == 0:
            raise ValueError("Missing Newton jaw contact surface")
