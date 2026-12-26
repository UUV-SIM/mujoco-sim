"""Specialize only the Standard valve panel integral in the resident R147 law."""

import warp as wp

from uuv_mujoco.physics.r147 import CD, CF
from uuv_mujoco.physics.warp_r147 import CHUNK, WarpR147, _balance, _pair, _reduce, _rotation


@wp.kernel
def _local_twist(ids: wp.array(dtype=int), poses: wp.array(dtype=wp.transform),
                 twists: wp.array(dtype=wp.spatial_vector), velocities: wp.array(dtype=wp.spatial_vectord),
                 mixed: int, errors: wp.array(dtype=int)):
    i = wp.tid()
    h = ids[i]
    q = _rotation(poses[h])
    u = wp.quat_rotate_inv(q, wp.vec3d(wp.spatial_top(twists[h])))
    w = wp.quat_rotate_inv(q, wp.vec3d(wp.spatial_bottom(twists[h])))
    if mixed != 0:
        # Reject extrapolation before converting to panel-local FP32.
        invalid = not wp.isfinite(u) or not wp.isfinite(w)
        for axis in range(3):
            if wp.abs(u[axis]) > wp.float64(1.5) or wp.abs(w[axis]) > wp.float64(5.):
                invalid = True
        if invalid:
            errors[i] = errors[i] | 2048
            velocities[i] = wp.spatial_vectord()
            return
    velocities[i] = _pair(u, w)


def _panel_kernel(scalar, vector):
    # Specialize the shared panel law at setup. Keep the exact indexing, summation
    # order and FP64 accumulator of warp_r147._surface for both variants.
    @wp.kernel(module="unique", enable_backward=False)
    def _panels(velocities: wp.array(dtype=wp.spatial_vectord), facets: wp.array2d(dtype=scalar),
                output: wp.array2d(dtype=wp.spatial_vectord)):
        world, block = wp.tid()
        velocity = velocities[world]
        u = vector(wp.spatial_top(velocity))
        w = vector(wp.spatial_bottom(velocity))
        force = wp.vec3d()
        moment = wp.vec3d()
        for k in range(CHUNK):
            f = block + output.shape[1] * k
            if f < facets.shape[1]:
                r = vector(facets[0, f], facets[1, f], facets[2, f])
                n = vector(facets[3, f], facets[4, f], facets[5, f])
                v = u + wp.cross(w, r)
                normal = wp.dot(n, v)
                tangent = v - normal*n
                speed = wp.max(scalar(0.), normal)
                traction = scalar(CD)*speed*speed*n + scalar(CF)*wp.length(tangent)*tangent
                load = facets[6, f] * traction
                force += wp.vec3d(load)
                moment += wp.vec3d(wp.cross(r, load))
        output[world, block] = _pair(force, moment)

    return _panels


_KERNELS = {"fp64": _panel_kernel(wp.float64, wp.vec3d),
            "mixed": _panel_kernel(wp.float32, wp.vec3)}


class ValveHull(WarpR147):
    """Use a preweighted view of the verified geometry and one twist per world."""

    def __init__(self, runtime, ids, device, motors, errors, precision):
        super().__init__(runtime, ids, device, motors, errors)
        self._precision = precision
        self._panels = _KERNELS[precision]
        # Multiply in binary64 in the same order as the original device kernel.
        # Never modify the registered table or the parent evaluator's copy.
        panels = self.dynamics.coupled.facets.T.copy()
        panels[6] *= self.scale.value
        dtype = wp.float64 if precision == "fp64" else wp.float32
        self.panels = wp.array(panels, dtype=dtype, device=self.device)

    @property
    def precision(self):
        """Precision is fixed for the lifetime of the graph."""
        return self._precision

    def _launch_surface(self, state):
        wp.launch(_local_twist, self.count, device=self.device,
                  inputs=[self.ids, state.body_q, state.body_qd, self.velocity,
                          int(self.precision == "mixed"), self.errors])
        wp.launch(self._panels, self.levels[0].shape, device=self.device,
                  inputs=[self.velocity, self.panels, self.levels[0]])

    def _launch_wet(self, state, reaction_world):
        self._launch_surface(state)
        for source, output in zip(self.levels, self.levels[1:]):
            wp.launch(_reduce, output.shape, device=self.device, inputs=[source, output])
        # One warp per block lets the long 155-ray balance span SMs at small batches.
        wp.launch(_balance, self.count, device=self.device, block_dim=32,
                  inputs=[self.ids, state.body_q, state.body_f, self.velocity, self.levels[-1],
                          self.fractions, self.currents, self.errors, self.buoyancy,
                          self.force, reaction_world, *self.inputs])
