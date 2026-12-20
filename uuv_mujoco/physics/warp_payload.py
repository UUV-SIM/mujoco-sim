"""Lift fixture loads and diagnostic contact readback for composed CUDA scenes."""
import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import warp as wp

from uuv_mujoco.subsea.plant import BAR_DRAG, BAR_WATER_DENSITY


@wp.kernel
def _bar_load(ids: wp.array(dtype=int), pose: wp.array(dtype=wp.transform),
              twist: wp.array(dtype=wp.spatial_vector), loads: wp.array(dtype=wp.spatial_vector),
              currents: wp.array(dtype=wp.vec3), half_sizes: wp.vec3, surface: float, lift: float):
    world = wp.tid()
    i = ids[world]
    rotation = wp.transform_get_rotation(pose[i])
    vertical = wp.quat_rotate_inv(rotation, wp.vec3(0.0, 0.0, 1.0))
    height = wp.max(1.e-6, wp.dot(wp.abs(vertical), half_sizes))
    depth = surface - wp.transform_get_translation(pose[i])[2]
    wet = wp.clamp((depth + height) / (2.0 * height), 0.0, 1.0)
    v = wp.spatial_top(twist[i]) - currents[world]
    force = wet * (wp.vec3(0.0, 0.0, lift) - BAR_DRAG * wp.cw_mul(v, wp.abs(v)))
    loads[i] += wp.spatial_vector(force, wp.vec3())


class WarpBar:
    """Only a centered axis-aligned box is a supported lift fixture."""

    def __init__(self, plant):
        m = plant.model
        geom = m.geom("test_bar_grip")
        body = m.body("test_bar").id
        if (geom.type[0] != mj.mjtGeom.mjGEOM_BOX or geom.bodyid[0] != body
                or np.any(m.body_ipos[body]) or np.any(geom.pos)
                or not np.allclose(geom.quat, [1., 0., 0., 0.])):
            raise ValueError("Expected a centered box for the lift bar")
        self.sizes = wp.vec3(*geom.size)
        self.lift = float(-8. * np.prod(geom.size) * BAR_WATER_DENSITY * m.opt.gravity[2])
        self.ids = wp.array(plant.ids + body - 1, dtype=int, device=plant.device)

    def launch(self, plant, state):
        wp.launch(_bar_load, plant.worlds, device=plant.device,
                  inputs=[self.ids, state.body_q, state.body_qd, state.body_f, plant.hull.currents,
                          self.sizes, plant.hull.surface, self.lift])


def contact_samples(plant, count):
    """Read normal forces only when a consumer requests active contacts."""
    d = plant.data
    ids = wp.array(np.arange(count, dtype=np.int32), dtype=int, device=plant.device)
    forces = wp.empty(count, dtype=wp.spatial_vector, device=plant.device)
    with wp.ScopedDevice(plant.device):
        mjw.contact_force(plant.solver.mjw_model, d, ids, False, forces)
    geom, pos, frame = (array[:count].numpy() for array in (d.contact.geom, d.contact.pos, d.contact.frame))
    for pair, point, axes, force in zip(geom, pos, frame, forces.numpy(), strict=True):
        yield int(pair[0]), int(pair[1]), point, axes[0], float(force[0])
