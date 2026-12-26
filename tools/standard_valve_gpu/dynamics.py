"""Resident direct-force law and 50 Hz privileged alignment controller."""

import warp as wp

from uuv_mujoco.subsea.standard_valve import _TIP, _DEPTH, VALVE

TIP = wp.constant(wp.vec3(*_TIP))
SHAFT = wp.constant(wp.vec3(0.0, 0.0, 0.0))
SURFACE = wp.constant(-VALVE[2])
DEPTH = wp.constant(_DEPTH)
Motors = wp.types.vector(length=6, dtype=float)
Positions = wp.types.vector(length=17, dtype=float)
Velocities = wp.types.vector(length=16, dtype=float)


@wp.struct
class Record:
    """Last valid transition state, retained when peers continue after termination."""

    q: Positions
    v: Velocities
    ticks: int
    steps: int
    fault: int
    axial: float
    target: float
    approach: float
    turn: float
    pwm: int
    demand: Motors
    applied: Motors
    aligned: int
    streak: int
    bilateral_ticks: int
    purchased: int
    purchase_x: float
    reached: int
    gap: int
    longest_gap: int
    held: int
    high: float
    covered: float
    loads: wp.vec3
    peak: float
    before: float


@wp.struct
class Forces:
    linear: wp.spatial_vector
    quad: wp.spatial_vector
    offset: wp.vec3
    lift: float
    lag: float
    inverse: wp.array2d(dtype=float)


def parameters(plant):
    f = plant.constants
    out = Forces()
    out.linear = wp.spatial_vector(*f.linear)
    out.quad = wp.spatial_vector(*f.quad)
    out.offset = wp.vec3(*f.offset)
    out.lift, out.lag = f.lift, f.lag
    out.inverse = wp.array(f.inverse, dtype=float, device=plant.device)
    return out


@wp.func
def rotation(s: Record):
    return wp.quat(s.q[4], s.q[5], s.q[6], s.q[3])


@wp.func
def roll(s: Record):
    r = wp.quat_to_matrix(rotation(s))
    return wp.atan2(r[2, 1], r[2, 2])


@wp.func
def origin(s: Record):
    return wp.vec3(s.q[0], s.q[1], s.q[2])


@wp.func
def error(s: Record):
    a = roll(s)
    offset = wp.vec3(s.axial, DEPTH*wp.sin(a), -DEPTH*wp.cos(a))
    return (SHAFT - origin(s)) + offset - wp.quat_rotate(rotation(s), TIP)


@wp.func
def drag(f: Forces, v: wp.spatial_vector):
    return -wp.cw_mul(f.linear + wp.cw_mul(f.quad, wp.abs(v)), v)


@wp.kernel
def servo(rows: wp.array(dtype=Record), active: wp.array(dtype=int), f: Forces):
    i = wp.tid()
    s = rows[i]
    if active[i] == 0 or s.fault != 0:
        return
    speed = 0.13 if s.approach > 0.0 else 0.32
    s.axial = wp.clamp(s.axial + 0.02*speed*s.approach, -0.65, 0.0)
    s.target = wp.clamp(s.target + 0.02*0.48*s.turn, 0.0, wp.radians(92.0))
    q = rotation(s)
    v = wp.vec3(s.v[0], s.v[1], s.v[2])
    w = wp.vec3(s.v[3], s.v[4], s.v[5])
    # The target follows the measured hull roll around the lower lever.
    velocity = v + wp.quat_rotate(q, wp.cross(w, TIP + wp.vec3(0.0, 0.0, DEPTH)))
    force = wp.quat_rotate_inv(q, 440.0*error(s) - 119.0*velocity)
    rx = 21.0*(s.target-roll(s)) - 2.9*w[0] + 1.8*wp.sin(roll(s))
    rz = 21.0*wp.quat_to_matrix(q)[0, 1] - 4.0*w[2]
    desired = wp.spatial_vector(force, wp.vec3(rx, 0.0, rz))
    load = desired - drag(f, wp.spatial_vector(wp.quat_rotate_inv(q, v), w))
    for j in range(6):
        demand = f.inverse[j, 4]*load[5]
        for k in range(4):
            demand += f.inverse[j, k]*load[k]
        s.demand[j] = wp.clamp(demand, -35.0, 35.0)
    rows[i] = s


@wp.kernel
def apply(rows: wp.array(dtype=Record), active: wp.array(dtype=int), f: Forces,
          bodies: int, pose: wp.array(dtype=wp.transform), twist: wp.array(dtype=wp.spatial_vector),
          loads: wp.array(dtype=wp.spatial_vector), ctrl: wp.array(dtype=float)):
    i = wp.tid()
    j = i*bodies
    q = wp.transform_get_rotation(pose[j])
    # Newton's spatial twist is measured at the COM in world axes.
    linear = wp.quat_rotate_inv(q, wp.spatial_top(twist[j]))
    angular = wp.quat_rotate_inv(q, wp.spatial_bottom(twist[j]))
    resistance = drag(f, wp.spatial_vector(linear, angular))
    lift = wp.vec3(0.0, 0.0, f.lift*wp.clamp((SURFACE+0.15-wp.transform_get_translation(pose[j])[2])/0.30, 0.0, 1.0))
    force = wp.quat_rotate(q, wp.spatial_top(resistance)) + lift
    torque = wp.quat_rotate(q, wp.spatial_bottom(resistance)) + wp.cross(wp.quat_rotate(q, f.offset), lift)
    loads[j] = wp.spatial_vector(force, torque)
    if active[i] == 0:
        return
    s = rows[i]
    if s.fault != 0 and s.ticks % 10 == 0:
        return
    # The 100 Hz latch samples the same demand at ticks 0 and 5 of
    # each 10-tick servo block. Only the physical lag updates in between.
    for k in range(6):
        old = s.applied[k]
        s.applied[k] = old + f.lag*(s.demand[k]-old)
        ctrl[i*8+k] = s.applied[k]
    rows[i] = s
