"""Visual map adapter and inventories for display copies of the compiled model."""
import math

import mujoco as mj
import numpy as np


def map_inventory(model, data):
    """Return the compiled environment, including moving fixtures.

    Contact masks and ECHO group eligibility are separate. Neither establishes
    a hit. Rigid transforms are in the world frame, including the current pose
    of the passive valve. Spawn refers to the default free-body configuration.
    """
    if data.model is not model:
        raise ValueError("Map data belongs to a different scene")
    base = model.body("base_link").id
    geoms = []
    for i in range(model.ngeom):
        body = int(model.geom_bodyid[i])
        if model.body_rootid[body] == base:
            continue
        group = int(model.geom_group[i])
        mat = int(model.geom_matid[i])
        color = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[i]
        geoms.append(dict(id=i, name=model.geom(i).name, body=model.body(body).name,
                          type=mj.mjtGeom(int(model.geom_type[i])).name,
                          position_m=data.geom_xpos[i].tolist(),
                          rotation_world=data.geom_xmat[i].reshape(3, 3).tolist(),
                          size_m=model.geom_size[i].tolist(), rgba=color.tolist(), group=group,
                          material=model.material(mat).name if mat >= 0 else None,
                          visible=bool(group not in (3, 5) and color[3] > 0),
                          contact_masks=[int(model.geom_contype[i]), int(model.geom_conaffinity[i])],
                          echo_group_candidate=group in (0, 1, 2, 3)))
    site = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "echo_site")
    echo = None
    if site >= 0:
        forward = data.site_xmat[site].reshape(3, 3)[:, 0]
        local = data.xmat[base].reshape(3, 3).T @ forward
        echo = dict(position_m=data.site_xpos[site].tolist(), forward_world=forward.tolist(),
                    forward_flu=local.tolist(),
                    tilt_deg=math.degrees(math.atan2(-local[2], math.hypot(*local[:2]))))
    return dict(frame="world +Z up, metres", surface_z_m=0., spawn_m=model.body_pos[base].tolist(),
                base_position_m=data.xpos[base].tolist(), echo=echo, geometries=geoms)


def pool_missing_primitives(model, data):
    """Report only visible additions to the existing research PoolScene grids."""
    existing = {"pool_floor", "pool_wall_px", "pool_wall_nx", "pool_wall_py", "pool_wall_ny"}
    return [g for g in map_inventory(model, data)["geometries"]
            if g["visible"] and g["name"] not in existing and g["type"] != "mjGEOM_MESH"]


def visual_meshes(model, data):
    """Yield actual world-space draw geometry for one synchronized display copy.

    Use on a fresh external view, or filter by ID before adding to an existing
    grid. Do not append to a scene that already draws those same geoms.
    """
    from .geometry import surface_mesh
    for g in map_inventory(model, data)["geometries"]:
        if g["visible"]:
            vertices, faces = surface_mesh(model, g["id"])
            vertices = vertices @ np.asarray(g["rotation_world"]).T + g["position_m"]
            yield g, vertices, faces


def add_map_visuals(scene, model, data, *, prefix="/Environment", grid_exists=False):
    """Create removable Viser draw handles on an empty map or a research grid.

    The caller owns the handles. Refresh dynamic fixtures from a new display
    sample or use the existing Display body handles for animated maps.
    """
    extra = {g["id"] for g in pool_missing_primitives(model, data)} if grid_exists else None
    handles = []
    for g, vertices, faces in visual_meshes(model, data):
        if extra is not None and g["id"] not in extra:
            continue
        color = tuple(round(255 * x) for x in g["rgba"][:3])
        handles.append(scene.add_mesh_simple(
            f"{prefix}/geom{g['id']}", vertices.astype(np.float32), faces,
            color=color, opacity=g["rgba"][3], flat_shading=g["type"] == "mjGEOM_BOX",
            cast_shadow=True, receive_shadow=True))
    return handles
