"""Device implementation of the sealed Standard valve task and its separate baseline."""

import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5

from .dynamics import Record, SHAFT, TIP, error, origin, roll, rotation


@wp.func
def clear(s: Record):
    return s.loads[2] == 0.0 and s.q[13] >= 0.0125


@wp.func
def retreat(s: Record):
    return s.purchase_x - s.q[0] if s.purchased != 0 else 0.0


@wp.func
def axial_offset(s: Record):
    return (s.q[0] - SHAFT[0]) + wp.quat_rotate(rotation(s), TIP)[0]


@wp.func
def progress(s: Record):
    if s.aligned == 0:
        return 2.0*(1.0 - wp.clamp(-axial_offset(s)/0.20, 0.0, 1.0))
    closure = wp.clamp((0.0135-s.q[13])/0.006, 0.0, 1.0)
    if s.purchased == 0:
        return 2.0 + closure + wp.min(float(s.streak)/50.0, 1.0)
    value = 4.0 + 4.0*s.covered/85.0
    if s.reached != 0:
        value += 1.0 - closure + wp.min(float(s.held)/1000.0, 1.0)
        value += 2.0*wp.clamp(retreat(s)/0.50, 0.0, 1.0)
    return value


@wp.func
def observe(i: int, s: Record, obs: wp.array2d(dtype=float)):
    obs[i, 0] = s.axial/0.2
    obs[i, 1] = axial_offset(s)/0.2
    e = error(s)
    for j in range(3):
        obs[i, 2+j] = e[j]/0.05
        obs[i, 5+j] = s.v[j]/0.4
        obs[i, 8+j] = s.v[3+j]
    r = wp.quat_to_matrix(rotation(s))
    obs[i, 11] = roll(s)/wp.radians(90.0)
    obs[i, 12] = r[0, 2]*5.0
    obs[i, 13] = r[0, 1]*5.0
    obs[i, 14] = s.target/wp.radians(92.0)
    obs[i, 15] = wp.degrees(s.q[16])/90.0
    obs[i, 16] = s.v[15]
    obs[i, 17] = s.q[13]/0.0135
    obs[i, 18] = s.loads[0]/80.0
    obs[i, 19] = s.loads[1]/80.0
    obs[i, 20] = float(s.streak > 0)
    obs[i, 21] = float(s.streak)/150.0
    obs[i, 22] = float(s.aligned)
    obs[i, 23] = float(s.purchased)
    obs[i, 24] = s.covered/85.0
    obs[i, 25] = float(s.longest_gap)/50.0
    obs[i, 26] = float(s.reached)
    obs[i, 27] = float(clear(s))
    obs[i, 28] = float(s.held)/1000.0
    obs[i, 29] = retreat(s)/0.5
    obs[i, 30] = 1.0-float(s.steps)/75.0
    for j in range(31):
        obs[i, j] = wp.clamp(obs[i, j], -1.0, 1.0)


@wp.func
def state(s: Record, i: int, q: wp.array2d(dtype=float), v: wp.array2d(dtype=float)):
    for k in range(17):
        s.q[k] = q[i, k]
    for k in range(16):
        s.v[k] = v[i, k]
    return s


@wp.kernel
def initialize(rows: wp.array(dtype=Record), axial: wp.array(dtype=float),
               q: wp.array2d(dtype=float), v: wp.array2d(dtype=float),
               obs: wp.array2d(dtype=float)):
    i = wp.tid()
    s = state(Record(), i, q, v)
    s.axial = axial[i]
    s.pwm = 1500
    observe(i, s, obs)
    rows[i] = s


@wp.kernel
def reference(rows: wp.array(dtype=Record), actions: wp.array2d(dtype=float)):
    i = wp.tid()
    s = rows[i]
    if s.aligned == 0:
        actions[i, 0] = 1.0
        actions[i, 1] = 0.0
        actions[i, 2] = -1.0
    elif s.reached != 0 and wp.degrees(s.q[16]) >= 87.0:
        actions[i, 0] = -float(clear(s))
        actions[i, 1] = 0.0
        actions[i, 2] = -1.0
    else:
        actions[i, 0] = 0.0
        actions[i, 1] = float(s.streak >= 150 or s.target > 0.0)
        actions[i, 2] = 1.0


@wp.kernel
def command(rows: wp.array(dtype=Record), actions: wp.array2d(dtype=float),
            active: wp.array(dtype=int), commands: wp.array2d(dtype=float),
            errors: wp.array(dtype=int)):
    i = wp.tid()
    if active[i] == 0:
        return
    s = rows[i]
    for j in range(3):
        if not wp.isfinite(actions[i, j]) or wp.abs(actions[i, j]) > 1.0:
            errors[i] = errors[i] | 1
            return
    s.before = progress(s)
    s.approach = actions[i, 0]
    s.turn = actions[i, 1]
    grip = actions[i, 2]
    if s.aligned == 0:
        grip = -1.0
    elif s.reached == 0 or not clear(s):
        s.approach = 0.0
    if s.purchased == 0 or (s.reached != 0 and s.streak == 0):
        s.turn = 0.0
    s.pwm = int(wp.rint(wp.float64(1500.0) - wp.float64(400.0)*wp.float64(grip)))
    commands[i, 4] = 1.0
    commands[i, 5] = float(s.pwm)
    rows[i] = s


@wp.kernel
def contacts(cone: int, handle: int, fingers: wp.array(dtype=int), q: wp.array2d(dtype=float),
             count: wp.array(dtype=int), worlds: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i),
             point: wp.array(dtype=wp.vec3), frame: wp.array(dtype=wp.mat33),
             friction: wp.array(dtype=vec5), dim: wp.array(dtype=int),
             address: wp.array2d(dtype=int), adhesion: wp.array(dtype=float),
             efc: wp.array2d(dtype=float), loads: wp.array2d(dtype=float)):
    c = wp.tid()
    if c >= count[0]:
        return
    w = worlds[c]
    force = contact_force_fn(cone, frame, friction, dim, address, adhesion, efc, count, w, c, False)[0]
    if not wp.isfinite(force):
        wp.atomic_add(loads, w, 4, 1.0)
        return
    if force <= 1.e-6:
        return
    wp.atomic_add(loads, w, 2, force)
    a = geom[c][0]
    b = geom[c][1]
    n = wp.vec3(frame[c][0, 0], frame[c][0, 1], frame[c][0, 2])
    if b == handle:
        b = a
        a = handle
        n = -n
    if a != handle or b < 0 or b >= fingers.shape[0] or fingers[b] < 0:
        wp.atomic_add(loads, w, 3, 1.0)
        return
    side = fingers[b]
    axis = wp.vec3(0.0, wp.cos(q[w, 16]), wp.sin(q[w, 16]))
    if side == 1:
        axis = -axis
    if wp.dot(n, axis) > 0.5 and wp.dot(point[c] - SHAFT, axis) > 0.010:
        wp.atomic_add(loads, w, side, force)


@wp.func
def purchase(s: Record):
    angle = wp.degrees(s.q[16])
    bilateral = wp.min(s.loads[0], s.loads[1]) >= 0.5
    s.streak = s.streak+1 if bilateral else 0
    s.bilateral_ticks += int(bilateral)
    if s.purchased == 0 and s.streak >= 50 and wp.max(s.high, angle) <= 5.0:
        s.purchase_x = s.q[0]
        s.purchased = 1
    if s.purchased != 0 and s.reached == 0:
        s.gap = 0 if bilateral else s.gap+1
        s.longest_gap = wp.max(s.longest_gap, s.gap)
        if bilateral:
            s.covered += wp.max(0.0, wp.min(85.0, angle) - s.high)
        s.reached = int(angle >= 85.0)
    s.high = wp.max(s.high, angle)
    released = s.loads[2] == 0.0 and s.q[13] >= 0.01215
    stable = (s.reached != 0 and released and angle >= 85.0 and angle <= 95.0
              and wp.abs(wp.degrees(s.v[15])) <= 5.0)
    s.held = s.held+1 if stable else 0
    return s


@wp.kernel
def sample(rows: wp.array(dtype=Record), active: wp.array(dtype=int), loads: wp.array2d(dtype=float),
           q: wp.array2d(dtype=float), v: wp.array2d(dtype=float), a: wp.array2d(dtype=float),
           overflow: wp.array(dtype=int), count: wp.array(dtype=int), capacity: int,
           clock: wp.array(dtype=float), errors: wp.array(dtype=int), trace: wp.array2d(dtype=Record)):
    i = wp.tid()
    if overflow[i] != 0 or count[0] < 0 or count[0] > capacity:
        errors[i] = errors[i] | 2
    if loads[i, 4] != 0.0 or not wp.isfinite(loads[i, 2]):
        errors[i] = errors[i] | 4
    for j in range(16):
        if not wp.isfinite(v[i, j]) or not wp.isfinite(a[i, j]):
            errors[i] = errors[i] | 8
    for k in range(17):
        if not wp.isfinite(q[i, k]):
            errors[i] = errors[i] | 8
    s = rows[i]
    if active[i] == 0 or (s.fault != 0 and s.ticks % 10 == 0):
        return
    s = state(s, i, q, v)
    s.ticks += 1
    stamp = 0.002*float(s.ticks)
    if not wp.isfinite(clock[i]) or wp.abs(clock[i]-stamp) > 0.000002:
        errors[i] = errors[i] | 16
    clock[i] = stamp
    s.loads = wp.vec3(loads[i, 0], loads[i, 1], loads[i, 2])
    s.peak = wp.max(s.peak, s.loads[2])
    if loads[i, 3] != 0.0:
        s.fault = 1
    if s.loads[2] > 500.0:
        s.fault = 2
    s = purchase(s)
    rows[i] = s
    if i < trace.shape[0]:
        trace[i, (s.ticks-1)%100] = s


@wp.func
def success(s: Record):
    return (s.covered >= 76.5 and s.longest_gap <= 50 and s.held >= 1000
            and retreat(s) >= 0.50 and s.fault == 0)


@wp.kernel
def finish(rows: wp.array(dtype=Record), obs: wp.array2d(dtype=float), reward: wp.array(dtype=float),
           terminated: wp.array(dtype=int), truncated: wp.array(dtype=int), active: wp.array(dtype=int)):
    i = wp.tid()
    reward[i] = 0.0
    if active[i] == 0:
        return
    s = rows[i]
    s.steps += 1
    if s.axial == 0.0 and wp.length(error(s)) <= 0.002:
        s.aligned = 1
    done = success(s) or s.fault != 0
    timeout = s.steps == 75 and not done
    terminated[i] = int(done)
    truncated[i] = int(timeout)
    active[i] = int(not done and not timeout)
    reward[i] = progress(s)-s.before-0.01 + 5.0*float(success(s)) - 5.0*float(s.fault != 0)
    observe(i, s, obs)
    rows[i] = s
