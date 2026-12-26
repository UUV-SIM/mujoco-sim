"""Device kernels for two independent 31-64-64 tanh networks.

Parameters are stored in NumPy row-major order, actor first (including
three log standard deviations), then critic. Each hidden activation
stores the two networks side by side. Reductions use a fixed order.
"""
import warp as wp

wp.set_module_options({"enable_backward": False})

Vector = wp.array(dtype=wp.float32)
Matrix = wp.array2d(dtype=wp.float32)
Indices = wp.array(dtype=wp.int32)

# Offsets relative to the start of a network.
B1 = 31 * 64
W2 = B1 + 64
B2 = W2 + 64 * 64
HEAD = B2 + 64
LOG_STD = HEAD + 65 * 3
CRITIC = LOG_STD + 3
COUNT = CRITIC + HEAD + 65


@wp.kernel
def hidden(x: Matrix, weights: Vector, layer: int, y: Matrix):
    i, j = wp.tid()
    base = (j // 64) * CRITIC
    column = j % 64
    width = 31
    offset = 0
    if layer == 2:
        width = 64
        offset = (j // 64) * 64
        base += W2
    value = weights[base + 64 * width + column]
    for k in range(width):
        value += weights[base + k * 64 + column] * x[i, offset + k]
    y[i, j] = wp.tanh(value)


@wp.kernel
def output(x: Matrix, weights: Vector, y: Matrix):
    i, j = wp.tid()
    start = HEAD + j
    stride = 3
    offset = 0
    if j == 3:
        start = CRITIC + HEAD
        stride = 1
        offset = 64
    value = weights[start + 64 * stride]
    for k in range(64):
        value += x[i, offset + k] * weights[start + k * stride]
    y[i, j] = value


@wp.func
def density(z: float, mu: float, ls: float):
    dev = (z - mu) * wp.exp(-ls)
    jac = 2.0 * (0.69314718056 - wp.abs(z) - wp.log(1.0 + wp.exp(-2.0 * wp.abs(z))))
    return -0.5 * dev * dev - ls - 0.9189385332 - jac


@wp.kernel
def sample(y: Matrix, weights: Vector, seed: int, offset: int, deterministic: int,
           first: int, z: Matrix, logp: Vector, values: Vector, actions: Matrix):
    i = wp.tid()
    state = wp.rand_init(seed, offset + i)
    total = float(0.0)
    for k in range(3):
        mu = y[i, k]
        ls = weights[LOG_STD + k]
        latent = mu
        if deterministic == 0:
            latent += wp.randn(state) * wp.exp(ls)
        total += density(latent, mu, ls)
        z[first + i, k] = latent
        actions[i, k] = wp.tanh(latent)
    logp[first + i] = total
    values[first + i] = y[i, 3]


@wp.kernel
def bootstrap(y: Matrix, first: int, values: Vector):
    i = wp.tid()
    values[first + i] = y[i, 3]


@wp.kernel
def gae(rewards: Vector, values: Vector, end: Indices, timeout: Indices, mask: Indices,
        worlds: int, horizon: int, gamma: float, lam: float, adv: Vector, target: Vector,
        fault: Indices):
    i = wp.tid()
    tail = float(0.0)
    for t in range(horizon):
        j = (horizon - 1 - t) * worlds + i
        if (end[j] < 0 or end[j] > 1 or timeout[j] < 0 or timeout[j] > 1
                or (t > 0 and mask[j] == 0 and mask[j + worlds] != 0)):
            wp.atomic_max(fault, 0, 1)
        if mask[j] == 0:
            tail = 0.0
            target[j] = 0.0
        else:
            if end[j] != 0 or timeout[j] != 0:
                tail = 0.0
            boot = float(0.0)
            if end[j] == 0:
                boot = values[j + worlds]
            tail = rewards[j] + gamma * boot - values[j] + gamma * lam * tail
            target[j] = tail + values[j]
            if (not wp.isfinite(tail) or mask[j] != 1 or end[j] + timeout[j] > 1
                    or (t == 0 and end[j] + timeout[j] != 1)
                    or (t > 0 and end[j] + timeout[j] + mask[j + worlds] != 1)):
                wp.atomic_max(fault, 0, 1)
        adv[j] = tail
    if mask[i] != 1:
        wp.atomic_max(fault, 0, 1)


@wp.kernel
def moments(adv: Vector, mask: Indices, size: int, count: Indices, stats: Vector):
    n = int(0)
    total = wp.float64(0.0)
    for i in range(size):
        if mask[i] == 1:
            n += 1
            total += wp.float64(adv[i])
    mean = total / wp.float64(wp.max(n, 1))
    variance = wp.float64(0.0)
    for i in range(size):
        if mask[i] == 1:
            delta = wp.float64(adv[i]) - mean
            variance += delta * delta
    count[0] = n
    stats[0] = float(mean)
    stats[1] = float(wp.sqrt(variance / wp.float64(wp.max(n, 1))))


@wp.kernel
def standardize(adv: Vector, mask: Indices, stats: Vector, normalized: Vector):
    i = wp.tid()
    normalized[i] = 0.0
    if mask[i] == 1:
        normalized[i] = (adv[i] - stats[0]) / (stats[1] + 1.e-8)


@wp.kernel
def permute(mask: Indices, seed: int, offset: int, keys: Indices, order: Indices):
    i = wp.tid()
    # Sort padding after all valid rows. Stable sort breaks ties by index.
    state = wp.rand_init(seed, offset + i)
    keys[i] = wp.randi(state, 0, 2147483646) if mask[i] != 0 else 2147483647
    order[i] = i


@wp.kernel
def gather(x: Matrix, order: Indices, start: int, xb: Matrix):
    i, j = wp.tid()
    xb[i, j] = x[order[start + i], j]


@wp.kernel
def objective(y: Matrix, weights: Vector, z: Matrix, old: Vector, adv: Vector, target: Vector,
              order: Indices, start: int, n: int, dy: Matrix, losses: Matrix, fault: Indices):
    i = wp.tid()
    row = order[start + i]
    logp = float(0.0)
    for k in range(3):
        logp += density(z[row, k], y[i, k], weights[LOG_STD + k])
    delta = logp - old[row]
    ratio = wp.exp(delta)
    clipped = wp.clamp(ratio, 0.8, 1.2)
    a = adv[row]
    diff = y[i, 3] - target[row]
    if not wp.isfinite(ratio) or not wp.isfinite(delta) or not wp.isfinite(diff):
        wp.atomic_max(fault, 0, 2)
    coeff = float(0.0)
    if ratio * a <= clipped * a:
        coeff = -ratio * a / float(n)
    for k in range(3):
        err = z[row, k] - y[i, k]
        score = err * wp.exp(-2.0 * weights[LOG_STD + k])
        dy[i, k] = coeff * score
        dy[i, k + 4] = coeff * (err * score - 1.0)
    dy[i, 3] = diff / float(n)
    losses[i, 0] = -wp.min(ratio * a, clipped * a)
    losses[i, 1] = 0.5 * diff * diff
    losses[i, 2] = float(ratio != clipped)
    losses[i, 3] = ratio - 1.0 - delta


@wp.kernel
def propagate(h: Matrix, weights: Vector, dy: Matrix, layer: int, dh: Matrix):
    i, j = wp.tid()
    net = j // 64
    base = net * CRITIC
    row = j % 64
    width = 64
    offset = net * 64
    index = base + W2 + row * 64
    if layer == 2:
        width = 3 if net == 0 else 1
        offset = net * 3
        index = base + HEAD + row * width
    grad = float(0.0)
    for k in range(width):
        grad += weights[index + k] * dy[i, offset + k]
    dh[i, j] = grad * (1.0 - h[i, j] * h[i, j])


@wp.func
def parameter_grad(x: Matrix, dy: Matrix, n: int, index: int, width: int,
                   height: int, x_start: int, y_start: int):
    row = index // width
    column = y_start + index % width
    grad = float(0.0)
    for i in range(n):
        a = float(1.0)
        if row < height:
            a = x[i, x_start + row]
        grad += a * dy[i, column]
    return grad


@wp.kernel
def gradients(x: Matrix, h: Matrix, k: Matrix, dh: Matrix, dk: Matrix, dy: Matrix,
              n: int, grad: Vector):
    j = wp.tid()
    net = j // CRITIC
    index = j % CRITIC
    offset = net * 64
    if index < W2:
        grad[j] = parameter_grad(x, dh, n, index, 64, 31, 0, offset)
    elif index < HEAD:
        grad[j] = parameter_grad(h, dk, n, index - W2, 64, 64, offset, offset)
    elif index < LOG_STD:
        width = 3 if net == 0 else 1
        grad[j] = parameter_grad(k, dy, n, index - HEAD, width, 64, offset, net * 3)
    else:
        grad[j] = parameter_grad(k, dy, n, index - LOG_STD, 3, 0, 0, 4)


@wp.kernel
def summarize(grad: Vector, losses: Matrix, n: int, batch: int, stats: Matrix, fault: Indices):
    j = wp.tid()
    total = wp.float64(0.0)
    if j < 4:
        for i in range(n):
            total += wp.float64(losses[i, j])
        total /= wp.float64(n)
    else:
        first = 0 if j == 4 else CRITIC
        last = CRITIC if j == 4 else COUNT
        for i in range(first, last):
            g = wp.float64(grad[i])
            total += g * g
        total = wp.sqrt(total)
    stats[batch, j] = float(total)
    if not wp.isfinite(float(total)):
        wp.atomic_max(fault, 0, 3)


@wp.kernel
def adam(weights: Vector, m: Vector, v: Vector, grad: Vector, stats: Matrix, batch: int,
         lr: float, correction1: float, correction2: float, fault: Indices):
    j = wp.tid()
    if fault[0] == 0:
        net = j // CRITIC
        norm = stats[batch, 4 + net]
        g = grad[j] * wp.min(1.0, 0.5 / wp.max(norm, 1.e-12))
        m[j] = 0.9 * m[j] + 0.1 * g
        v[j] = 0.999 * v[j] + 0.001 * g * g
        rate = lr if net == 0 else 3.0 * lr
        new = weights[j] - rate * (m[j] / correction1) / (wp.sqrt(v[j] / correction2) + 1.e-8)
        if j >= LOG_STD and j < CRITIC:
            new = wp.clamp(new, -4.0, 0.0)
        weights[j] = new
        if not wp.isfinite(new) or not wp.isfinite(v[j]):
            wp.atomic_max(fault, 0, 4)
