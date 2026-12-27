"""Two independent tanh networks with a diagonal Gaussian in latent action space."""

from hashlib import sha256

import numpy as np


def initialize(inputs, actions, rng, width=64, sigma=0.35):
    def network(outputs, gain):
        def weight(n, m, scale):
            q, _ = np.linalg.qr(rng.normal(size=(max(m, n), min(m, n))))
            return scale * (q if n >= m else q.T)

        return [weight(inputs, width, np.sqrt(2)), np.zeros(width),
                weight(width, width, np.sqrt(2)), np.zeros(width),
                weight(width, outputs, gain), np.zeros(outputs)]

    return network(actions, 0.01) + [np.full(actions, np.log(sigma))] + network(1, 1)


def forward(net, x):
    w, b, u, c, v, d = net
    h = np.tanh(x @ w + b)
    k = np.tanh(h @ u + c)
    return k @ v + d, (x, h, k)


def backward(net, cache, grad):
    x, h, k = cache
    dk = (grad @ net[4].T) * (1 - k**2)
    dh = (dk @ net[2].T) * (1 - h**2)
    return [x.T @ dh, dh.sum(0), h.T @ dk, dk.sum(0), k.T @ grad, grad.sum(0)]


def log_prob(mu, log_std, z):
    # log(1 - tanh(z)**2) without cancellation in saturated tails.
    jacobian = 2 * (np.log(2) - z - np.logaddexp(0, -2 * z))
    normal = -0.5 * ((z - mu) * np.exp(-log_std))**2 - log_std - 0.5 * np.log(2 * np.pi)
    return (normal - jacobian).sum(-1)


def policy_loss(net, x, z, old_logp, adv, clip=0.2):
    mu, cache = forward(net[:6], x)
    ls = net[6]
    delta = log_prob(mu, ls, z) - old_logp
    ratio = np.exp(delta)
    clipped = np.clip(ratio, 1 - clip, 1 + clip)
    loss = -np.minimum(ratio * adv, clipped * adv).mean()
    active = (ratio * adv <= clipped * adv)
    coeff = (-active.astype(float) * ratio * adv / len(x))[:, None]
    score = (z - mu) * np.exp(-2 * ls)
    gradients = backward(net, cache, coeff * score)
    gradients.append((coeff * ((z - mu) * score - 1)).sum(0))
    return loss, gradients, (ratio != clipped).mean(), (ratio - 1 - delta).mean()


def value_loss(net, x, target):
    y, cache = forward(net, x)
    diff = y[:, 0] - target
    return 0.5 * (diff**2).mean(), backward(net, cache, diff[:, None] / len(x))


def gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    """Arrays are time by worker. next_values must precede resets."""
    tail = np.zeros(rewards.shape[1])
    advantages = np.empty_like(rewards, dtype=float)
    for t in reversed(range(len(rewards))):
        boot = np.where(terminated[t], 0, next_values[t])
        carry = np.where(terminated[t] | truncated[t], 0, tail)
        tail = rewards[t] + gamma * boot - values[t] + gamma * lam * carry
        advantages[t] = tail
    return advantages, advantages + values


class Adam:
    def __init__(self, net):
        self.m = [np.zeros_like(w) for w in net]
        self.v = [np.zeros_like(w) for w in net]
        self.t = 0

    def step(self, net, gradients, lr):
        norm = np.sqrt(sum(np.sum(g**2) for g in gradients))
        if not np.isfinite(norm):
            raise FloatingPointError("non-finite PPO gradient")
        self.t += 1
        for w, g, m, v in zip(net, gradients, self.m, self.v, strict=True):
            g = g * min(1, 0.5 / max(norm, 1e-12))
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g**2
            w -= lr * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)
        return norm


def optimize(net, optimizers, batch, rng, epochs, size, lr):
    x, z, old_logp, adv, target = batch
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = []
    actor, critic = optimizers
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), size):
            i = order[start:start + size]
            pl, pg, frac, kl = policy_loss(net[:7], x[i], z[i], old_logp[i], adv[i])
            vl, vg = value_loss(net[7:], x[i], target[i])
            pnorm = actor.step(net[:7], pg, lr)
            np.clip(net[6], -4, 0, out=net[6])
            vnorm = critic.step(net[7:], vg, 3 * lr)
            stats.append([pl, vl, frac, kl, pnorm, vnorm])
    keys = ["policy_loss", "value_loss", "clip_fraction", "approx_kl", "actor_grad", "critic_grad"]
    return dict(zip(keys, np.mean(stats, axis=0), strict=True))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, net, identity):
    """Inference checkpoint. Observations already normalized by the sealed environment."""
    with path.open("xb") as stream:
        np.savez(stream, *net, env=identity, normalization="identity-v1")
    return digest(path)


def load(path, expected, identity, inputs, actions):
    if digest(path) != expected:
        raise ValueError("checkpoint digest mismatch")
    with np.load(path, allow_pickle=False) as data:
        if data["env"].item() != identity or data["normalization"].item() != "identity-v1":
            raise ValueError("incompatible environment or normalization")
        net = [data[f"arr_{i}"] for i in range(13)]
    shapes = initialize(inputs, actions, np.random.default_rng(0), width=net[0].shape[1])
    for w, template in zip(net, shapes, strict=True):
        if w.shape != template.shape or w.dtype != np.float64 or not np.isfinite(w).all():
            raise ValueError("invalid checkpoint parameters")
    return net
