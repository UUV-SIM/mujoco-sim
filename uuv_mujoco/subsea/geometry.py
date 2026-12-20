"""One source of visual triangles for Viser and optional OpenUSD output."""
import mujoco as mj
import numpy as np
import trimesh

from uuv_mujoco.viser_scene import compact_mesh


def surface_mesh(model, i, *, compact=True):
    typ = int(model.geom_type[i])
    size = model.geom_size[i]
    if typ == mj.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[i])
        v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        vertices = model.mesh_vert[v:v+model.mesh_vertnum[mesh]].copy()
        faces = model.mesh_face[f:f+model.mesh_facenum[mesh]].copy()
        # Do not weld the separate teeth or round away the pin slots.
        if not compact or model.geom(i).name in ("newton_left", "newton_right"):
            return vertices, faces
        return compact_mesh(vertices, faces)
    if typ == mj.mjtGeom.mjGEOM_HFIELD:
        idx = int(model.geom_dataid[i])
        rows, cols = int(model.hfield_nrow[idx]), int(model.hfield_ncol[idx])
        adr = int(model.hfield_adr[idx])
        sx, sy, sz, _ = model.hfield_size[idx]
        heights = model.hfield_data[adr:adr + rows*cols].reshape(rows, cols)
        xx, yy = np.meshgrid(np.linspace(-sx, sx, cols), np.linspace(-sy, sy, rows))
        vertices = np.column_stack((xx.ravel(), yy.ravel(), heights.ravel()*sz))
        faces = []
        for row in range(rows-1):
            for col in range(cols-1):
                a = row*cols+col
                faces.extend(((a,a+1,a+cols), (a+1,a+cols+1,a+cols)))
        return vertices, np.asarray(faces, dtype=np.int32)
    if typ == mj.mjtGeom.mjGEOM_BOX:
        obj = trimesh.creation.box(extents=2 * size)
    elif typ == mj.mjtGeom.mjGEOM_SPHERE:
        obj = trimesh.creation.icosphere(subdivisions=2 if compact else 3, radius=size[0])
    elif typ == mj.mjtGeom.mjGEOM_ELLIPSOID:
        obj = trimesh.creation.icosphere(subdivisions=2 if compact else 3, radius=1)
        obj.apply_scale(size)
    elif typ == mj.mjtGeom.mjGEOM_CYLINDER:
        obj = trimesh.creation.cylinder(radius=size[0], height=2*size[1], sections=20 if compact else 48)
    elif typ == mj.mjtGeom.mjGEOM_CAPSULE:
        obj = trimesh.creation.capsule(radius=size[0], height=2*size[1], count=[12, 12] if compact else [20, 20])
    elif typ == mj.mjtGeom.mjGEOM_PLANE:
        x, y = (size[0] or 100, size[1] or 100)
        obj = trimesh.creation.box(extents=(2*x, 2*y, .002))
        obj.apply_translation((0, 0, -.001))
    else:
        raise ValueError(f'Unsupported MuJoCo geom type {typ} (geom {i})')
    return np.asarray(obj.vertices), np.asarray(obj.faces)
