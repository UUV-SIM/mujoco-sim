"""Resident R147 hull. Fixed-order reductions keep world sums independent."""
import numpy as np
import warp as wp

from .r147 import CD, CF, DISK_ASYMPTOTE, LIVE_PROFILE, SQRT_MIN_NORMAL, TERMS
from .warp_vehicle_hull import WarpVehicleHull, _pair, _transport, _world_wrench

_SQRT_MIN_NORMAL = wp.constant(wp.float64(SQRT_MIN_NORMAL))
CHUNK = 8
FAN = 32


@wp.func
def _rotation(pose: wp.transform):
    q = wp.transform_get_rotation(pose)
    return wp.normalize(wp.quatd(wp.float64(q[0]), wp.float64(q[1]), wp.float64(q[2]), wp.float64(q[3])))


@wp.kernel
def _surface(ids: wp.array(dtype=int), poses: wp.array(dtype=wp.transform),
             twists: wp.array(dtype=wp.spatial_vector), facets: wp.array2d(dtype=wp.float64),
             scale: wp.float64, velocities: wp.array(dtype=wp.spatial_vectord),
             output: wp.array2d(dtype=wp.spatial_vectord)):
    world, block = wp.tid()
    h = ids[world]
    q = _rotation(poses[h])
    u = wp.quat_rotate_inv(q, wp.vec3d(wp.spatial_top(twists[h])))
    w = wp.quat_rotate_inv(q, wp.vec3d(wp.spatial_bottom(twists[h])))
    if block == 0:
        velocities[world] = _pair(u, w)
    force = wp.vec3d()
    moment = wp.vec3d()
    for k in range(CHUNK):
        f = block + output.shape[1] * k
        if f < facets.shape[1]:
            r = wp.vec3d(facets[0, f], facets[1, f], facets[2, f])
            n = wp.vec3d(facets[3, f], facets[4, f], facets[5, f])
            v = u + wp.cross(w, r)
            normal = wp.dot(n, v)
            tangent = v - normal*n
            speed = wp.max(wp.float64(0.), normal)
            traction = wp.float64(CD)*speed*speed*n + wp.float64(CF)*wp.length(tangent)*tangent
            load = scale * facets[6, f] * traction
            force += load
            moment += wp.cross(r, load)
    output[world, block] = _pair(force, moment)


@wp.kernel
def _reduce(source: wp.array2d(dtype=wp.spatial_vectord), output: wp.array2d(dtype=wp.spatial_vectord)):
    world, block = wp.tid()
    total = wp.spatial_vectord()
    for lane in range(FAN):
        j = block + lane * output.shape[1]
        if j < source.shape[1]:
            total += source[world, j]
    output[world, block] = total


@wp.func
def _product(rows: wp.array(dtype=wp.spatial_vectord), v: wp.spatial_vectord):
    result = wp.spatial_vectord()
    for i in range(6):
        result[i] = wp.dot(rows[i], v)
    return result


@wp.func
def _disk(thrust: wp.float64, speed: wp.float64, coefficient: wp.float64):
    magnitude = wp.abs(thrust)
    if magnitude > wp.float64(0.) and magnitude < _SQRT_MIN_NORMAL:
        # Testing thrust * speed here can itself underflow to zero.
        if wp.sign(thrust)*speed <= wp.float64(0.):
            return thrust
        x = wp.abs(speed) * wp.sqrt(coefficient) / wp.sqrt(magnitude)
        if x >= wp.float64(DISK_ASYMPTOTE) and wp.isfinite(x):
            return thrust / x
    else:
        if thrust*speed <= wp.float64(0.):
            return thrust
        x = wp.abs(speed) * wp.sqrt(coefficient / magnitude)
    q = wp.float64(1.) + x
    for k in range(7):
        q -= (q*q*(q-x)-wp.float64(1.)) / (q*(wp.float64(3.)*q-wp.float64(2.)*x))
    return thrust / q


@wp.func
def _jets(rays: wp.array2d(dtype=wp.float64), thrust: wp.spatial_vectord, v: wp.spatial_vectord):
    load = wp.spatial_vectord()
    for i in range(rays.shape[0]):
        t = thrust[int(rays[i, 0])] * rays[i, 1]
        if t > wp.float64(0.):
            row = wp.spatial_vectord(rays[i, 2], rays[i, 3], rays[i, 4], rays[i, 5], rays[i, 6], rays[i, 7])
            jet = rays[i, 9] * wp.sqrt(t)
            speed = wp.dot(row, v)
            if jet < _SQRT_MIN_NORMAL and wp.isfinite(speed):
                # The same saturated, dimensionless jet ratio as Loads.evaluate.
                speed = wp.clamp(speed, -jet, jet) / jet
                jet = wp.float64(1.)
            a = wp.max(speed, wp.float64(0.))
            b = wp.max(speed + jet, wp.float64(0.))
            change = wp.clamp(wp.float64(.45)*(b*b - a*a)/(jet*jet), wp.float64(0.), wp.float64(1.))
            load -= (change * t * rays[i, 8]) * row
    return load


@wp.kernel
def _balance(
    ids: wp.array(dtype=int), poses: wp.array(dtype=wp.transform), body_f: wp.array(dtype=wp.spatial_vector),
    velocity: wp.array(dtype=wp.spatial_vectord), surface: wp.array2d(dtype=wp.spatial_vectord),
    fractions: wp.array(dtype=float), currents: wp.array(dtype=wp.vec3), errors: wp.array(dtype=int),
    buoyancy: wp.array(dtype=wp.vec4), force: wp.array2d(dtype=float), shaft: wp.array(dtype=wp.vec3),
    live: int, centroids: wp.array(dtype=wp.vec3), center: wp.vec3d,
    modes: wp.array(dtype=wp.spatial_vectord), inverse_modes: wp.array(dtype=wp.spatial_vectord),
    eigenvalues: wp.spatial_vectord,
    rays: wp.array2d(dtype=wp.float64),
    basis: wp.array(dtype=wp.spatial_vectord), transpose: wp.array(dtype=wp.spatial_vectord),
    added: wp.array(dtype=wp.spatial_vectord), projection: wp.array(dtype=wp.spatial_vectord),
    dry: wp.spatial_vectord, deviator: wp.mat33d, arm: wp.vec3d, display_point: wp.vec3, damping: wp.vec3d,
    lift: wp.float64, weight: wp.float64, disk: wp.float64, terms: wp.array2d(dtype=wp.spatial_vectord),
):
    i = wp.tid()
    h = ids[i]
    q = _rotation(poses[h])
    origin = wp.transform_get_translation(poses[h])
    point = origin + wp.quat_rotate(wp.transform_get_rotation(poses[h]), display_point)
    lever = arm
    fraction = wp.float64(1.)
    if live != 0:
        if (not wp.isfinite(fractions[i]) or fractions[i] < 0. or fractions[i] > 1.
                or not wp.isfinite(wp.length(centroids[i])) or wp.length(currents[i]) != 0.):
            errors[i] = errors[i] | 32
            return
        fraction = wp.float64(fractions[i])
        if fraction < wp.float64(1.):
            shift = wp.vec3d(centroids[i]) - wp.vec3d(origin) - wp.quat_rotate(q, center)
            lever = arm + wp.quat_rotate_inv(q, shift)
            point += wp.vec3(shift)
    elif fractions[i] < .9999999 or wp.length(currents[i]) > 0.:
        errors[i] = errors[i] | 16
        return
    buoy = fraction * lift
    buoyancy[i] = wp.vec4(point[0], point[1], point[2], float(buoy))
    v = velocity[i]
    u = wp.spatial_top(v)
    w = wp.spatial_bottom(v)
    z = deviator * u
    circulation = _pair(wp.cross(w, z), wp.cross(u, z))
    drag = _pair(wp.vec3d(), -wp.cw_mul(damping, w))
    static = wp.spatial_vectord()
    active = wp.spatial_vectord()
    for motor in range(6):
        static[motor] = wp.float64(force[i, motor])
        active[motor] = _disk(static[motor], wp.dot(basis[motor], v), disk)
    wake = fraction * _jets(rays, active, v)
    pressure = fraction * surface[i, 0]
    circulation *= fraction
    drag *= fraction
    active *= fraction
    wet = pressure + circulation + drag + wake + _product(transpose, active - static)
    up = wp.quat_rotate_inv(q, wp.vec3d(wp.float64(0.), wp.float64(0.), wp.float64(1.)))
    moment = wp.cross(lever, buoy * up)
    torque = wp.quat_rotate_inv(q, wp.vec3d(shaft[i]))
    wet -= _pair(wp.vec3d(), (wp.float64(1.) - fraction) * torque)
    rhs = wet + _product(transpose, static) + _pair((buoy - weight) * up, moment + torque)
    transport = fraction * _transport(_product(added, v), v)
    net = rhs - _transport(wp.cw_mul(dry, v), v) - transport
    if fraction < wp.float64(1.):
        modal = _product(inverse_modes, net)
        for j in range(6):
            x = fraction * eigenvalues[j]
            modal[j] = modal[j] * x / (wp.float64(1.) + x)
        inertia = -_product(modes, modal) - transport
    else:
        inertia = -_product(projection, net) - transport
    reaction = wet + inertia
    linear = wp.quat_rotate(q, wp.spatial_top(reaction) + buoy * up)
    angular = wp.quat_rotate(q, wp.spatial_bottom(reaction) + moment)
    body_f[h] += _world_wrench(wp.vec3(linear), wp.vec3(angular), shaft[i])
    terms[i, 0] = pressure
    terms[i, 1] = circulation
    terms[i, 2] = drag
    terms[i, 3] = wake
    terms[i, 4] = active
    terms[i, 5] = wet
    terms[i, 6] = inertia
    terms[i, 7] = _pair(linear, angular)


class WarpR147(WarpVehicleHull):
    """Reuse displacement and reset contracts. Do not run the diagonal hull."""

    _coupled = True

    def __init__(self, runtime, ids, device, motors, errors):
        super().__init__(runtime, ids, device)
        loads = runtime.cpu_fluid
        p = self.dynamics.coupled
        if self.geometry is None or loads.params is not p:
            raise ValueError("Coupled loads require matching displacement and inertia")
        self.facets = wp.array(p.facets.T.copy(), dtype=wp.float64, device=device)
        self.scale = wp.float64(-.5 * p.rho * p.scale)
        self.velocity = wp.empty(self.count, dtype=wp.spatial_vectord, device=device)
        self.terms = wp.empty((self.count, len(TERMS)), dtype=wp.spatial_vectord, device=device)
        self.levels = []
        size = (len(p.facets) + CHUNK - 1) // CHUNK
        while True:
            self.levels.append(wp.empty((self.count, size), dtype=wp.spatial_vectord, device=device))
            if size == 1:
                break
            size = (size + FAN - 1) // FAN

        def matrix(value):
            return wp.array(np.ascontiguousarray(value), dtype=wp.spatial_vectord, device=device)

        # Diagonalize D^-1/2 A D^-1/2 once. For immersion f, the projection
        # fA (D + fA)^-1 has eigenvalues fL/(1+fL) in the D^1/2 Q basis.
        root = np.sqrt(np.diag(p.dry))
        values, vectors = np.linalg.eigh(p.added / np.outer(root, root))
        self.inputs = [
            int(p.name == LIVE_PROFILE), self.centroids, self.geometry.center,
            matrix(root[:, None] * vectors), matrix(vectors.T / root), wp.spatial_vectord(*values),
            wp.array(p.rays, dtype=wp.float64, device=device), matrix(p.basis), matrix(p.basis.T),
            matrix(p.added), matrix(loads.projection), wp.spatial_vectord(*np.diag(p.dry)),
            wp.mat33d(*loads.deviator.flat), wp.vec3d(*p.arm), self.cob, wp.vec3d(*p.damping),
            wp.float64(self.lift), wp.float64(p.weight), wp.float64(p.disk), self.terms,
        ]
        self.force, self.errors = motors.force, errors

    def _launch_wet(self, state, reaction_world):
        wp.launch(_surface, self.levels[0].shape, device=self.device,
                  inputs=[self.ids, state.body_q, state.body_qd, self.facets, self.scale, self.velocity, self.levels[0]])
        for source, output in zip(self.levels, self.levels[1:]):
            wp.launch(_reduce, output.shape, device=self.device, inputs=[source, output])
        wp.launch(_balance, self.count, device=self.device,
                  inputs=[self.ids, state.body_q, state.body_f, self.velocity, self.levels[-1],
                          self.fractions, self.currents, self.errors, self.buoyancy,
                          self.force, reaction_world, *self.inputs])
