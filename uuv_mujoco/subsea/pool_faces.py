"""Identify actual water-facing pool boundaries from compiled collision boxes."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np


@dataclass(frozen=True)
class Face:
    geom_id: int
    side: str


@dataclass(frozen=True)
class Pool:
    x0: float
    x1: float
    y0: float
    y1: float
    bottom: float
    top: float
    faces: tuple[Face, ...]


def pool_from_model(model):
    """Return a closed, axis-aligned pool, or None for an unsupported scene."""
    variants = (
        ('pool_floor', 'pool_wall_nx', 'pool_wall_px', 'pool_wall_ny', 'pool_wall_py'),
        ('seabed', 'tank_end_-1', 'tank_end_1', 'tank_side_-1', 'tank_side_1'),
    )
    for names in variants:
        ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, n) for n in names]
        if any(i < 0 for i in ids):
            continue
        bounds = []
        for i in ids:
            if model.geom_bodyid[i] != 0 or model.geom_type[i] != mj.mjtGeom.mjGEOM_BOX:
                return None
            rot = np.empty(9)
            mj.mju_quat2Mat(rot, model.geom_quat[i])
            rot = np.abs(rot.reshape(3, 3))
            if not np.allclose(rot.sum(axis=0), 1, atol=1e-6) or not np.allclose(rot.sum(axis=1), 1, atol=1e-6) or not np.allclose(rot, np.round(rot), atol=1e-6):
                return None
            ext = rot @ model.geom_size[i]
            pos = model.geom_pos[i]
            bounds.append((pos-ext, pos+ext))
        floor, nx, px, ny, py = bounds
        x0, x1 = nx[1][0], px[0][0]
        y0, y1 = ny[1][1], py[0][1]
        bottom = floor[1][2]
        top = nx[1][2]
        if not (x0 < x1 and y0 < y1 and bottom < top):
            return None
        if not all(np.isclose(w[0][2], bottom) and np.isclose(w[1][2], top) for w in (nx, px, ny, py)):
            return None
        if not (floor[0][0] <= x0 and floor[1][0] >= x1 and floor[0][1] <= y0 and floor[1][1] >= y1):
            return None
        if not all(w[0][1] <= y0 and w[1][1] >= y1 for w in (nx, px)) or not all(w[0][0] <= x0 and w[1][0] >= x1 for w in (ny, py)):
            return None
        return Pool(*(float(v) for v in (x0, x1, y0, y1, bottom, top)), tuple(Face(i, side) for i, side in zip(ids, ('floor', '-x', '+x', '-y', '+y'))))
    return None
