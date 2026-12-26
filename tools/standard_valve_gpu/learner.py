"""Headless CUDA PPO. No simulation dependency or host training path."""
from hashlib import sha256
from math import isfinite
from numbers import Integral

import numpy as np
import warp as wp

from tools.standard_valve_ppo.model import initialize

from . import ppo_kernels as kernels


MAX_COUNTER = 2**31 - 1
STATS = ("policy_loss", "value_loss", "clip_fraction", "approx_kl", "actor_grad", "critic_grad")


def validate_seeds(*groups):
    """Require exact integers across all lists before testing uniqueness."""
    seeds = [s for group in groups for s in group]
    if not seeds or any(isinstance(s, bool) or not isinstance(s, Integral)
                        or not 0 <= s <= MAX_COUNTER for s in seeds):
        raise ValueError("expected nonnegative signed 32-bit integer seeds")
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate or overlapping seeds")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Learner:
    """Use one stream and one reusable buffer per tensor. Steps are time-major."""

    def __init__(self, worlds, horizon, batch, seeds, device="cuda:0"):
        validate_seeds(seeds)
        if len(seeds) != 3 or min(worlds, horizon, batch) < 1:
            raise ValueError("expected three streams and positive dimensions")
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise ValueError("CUDA required")
        self.worlds, self.horizon, self.batch = worlds, horizon, batch
        self.size = worlds * horizon
        self.seeds = tuple(map(int, seeds))
        self.samples = self.shuffled = self.steps = 0
        net = initialize(31, 3, np.random.default_rng(self.seeds[0]))
        self.weights = wp.array(np.concatenate([w.ravel() for w in net]),
                                dtype=wp.float32, device=self.device)
        self.m, self.v = wp.zeros_like(self.weights), wp.zeros_like(self.weights)
        self.grad = wp.empty_like(self.weights)

        def space(shape, dtype=wp.float32):
            return wp.empty(shape, dtype=dtype, device=self.device)

        n, b = self.size, max(worlds, batch)
        self.x, self.z = space((n, 31)), space((n, 3))
        self.logp, self.values, self.reward = space(n), space(n + worlds), space(n)
        self.end, self.timeout, self.mask = (space(n, wp.int32) for _ in range(3))
        self.actions = space((worlds, 3))
        self.commands = space((n, 3))
        self.adv, self.target, self.normalized = space(n), space(n), space(n)
        self.count, self.fault = space(1, wp.int32), space(1, wp.int32)
        self.moments = space(2)
        self.keys, self.order = space(2 * n, wp.int32), space(2 * n, wp.int32)
        self.xb = space((batch, 31))
        self.h, self.k, self.dh, self.dk = (space((b, 128)) for _ in range(4))
        self.y, self.dy, self.losses = space((b, 4)), space((b, 7)), space((b, 4))
        self.begin()

    def _run(self, kernel, dim, *inputs):
        wp.launch(kernel, dim=dim, inputs=list(inputs), device=self.device)

    def _forward(self, x, n):
        self._run(kernels.hidden, (n, 128), x, self.weights, 1, self.h)
        self._run(kernels.hidden, (n, 128), self.h, self.weights, 2, self.k)
        self._run(kernels.output, (n, 4), self.k, self.weights, self.y)

    def begin(self):
        self.first = 0
        self.pending = False
        self.evaluation = False
        self.valid = 0
        self.fault.zero_()

    def act(self, obs, active, *, deterministic=False, external=None):
        """Store pre-step state. External actions are for evaluation traces only."""
        if self.pending or self.first >= self.size:
            raise RuntimeError("unexpected action")
        n = self.worlds
        wp.copy(self.x, obs, dest_offset=self.first * 31, count=n * 31)
        wp.copy(self.mask, active, dest_offset=self.first, count=n)
        self.pending = True
        self.evaluation |= deterministic
        if external is not None:
            if not deterministic:
                raise ValueError("external actions require evaluation")
            wp.copy(self.commands, external, dest_offset=self.first * 3, count=n * 3)
            return external
        if self.samples + n > MAX_COUNTER:
            raise OverflowError("sample stream exhausted")
        self._forward(obs, n)
        self._run(kernels.sample, n, self.y, self.weights, self.seeds[1], self.samples,
                  int(deterministic), self.first, self.z, self.logp, self.values, self.actions)
        if not deterministic:
            self.samples += n
        wp.copy(self.commands, self.actions, dest_offset=self.first * 3, count=n * 3)
        return self.actions

    def record(self, reward, terminated, truncated):
        if not self.pending:
            raise RuntimeError("missing action")
        for dest, src in ((self.reward, reward), (self.end, terminated), (self.timeout, truncated)):
            wp.copy(dest, src, dest_offset=self.first, count=self.worlds)
        self.first += self.worlds
        self.pending = False

    def _check(self):
        wp.synchronize_device(self.device)
        code = int(self.fault.numpy()[0])
        if code:
            raise FloatingPointError(f"invalid CUDA PPO transition or arithmetic ({code})")

    def prepare(self, last_obs, gamma=0.995, lam=0.95):
        """Use the following observation's value, including the final timeout."""
        if self.first != self.size or self.pending or self.valid or self.evaluation:
            raise RuntimeError("expected a fresh complete rollout")
        if not 0 <= gamma <= 1 or not 0 <= lam <= 1:
            raise ValueError("invalid GAE parameters")
        self._forward(last_obs, self.worlds)
        self._run(kernels.bootstrap, self.worlds, self.y, self.size, self.values)
        self._run(kernels.gae, self.worlds, self.reward, self.values, self.end, self.timeout,
                  self.mask, self.worlds, self.horizon, gamma, lam, self.adv, self.target, self.fault)
        self._run(kernels.moments, 1, self.adv, self.mask, self.size, self.count, self.moments)
        self._run(kernels.standardize, self.size, self.adv, self.mask, self.moments, self.normalized)
        self._check()
        self.valid = int(self.count.numpy()[0])
        if not 0 < self.valid <= self.size:
            raise ValueError("empty batch")
        return self.valid

    def _shuffle(self):
        if self.shuffled + self.size > MAX_COUNTER:
            raise OverflowError("shuffle stream exhausted")
        self._run(kernels.permute, self.size, self.mask, self.seeds[2], self.shuffled,
                  self.keys, self.order)
        wp.utils.radix_sort_pairs(self.keys, self.order, self.size)
        self.shuffled += self.size

    def _backward(self, start, n, index, stats):
        self._run(kernels.gather, (n, 31), self.x, self.order, start, self.xb)
        self._forward(self.xb, n)
        self._run(kernels.objective, n, self.y, self.weights, self.z, self.logp, self.normalized,
                  self.target, self.order, start, n, self.dy, self.losses, self.fault)
        self._run(kernels.propagate, (n, 128), self.k, self.weights, self.dy, 2, self.dk)
        self._run(kernels.propagate, (n, 128), self.h, self.weights, self.dk, 1, self.dh)
        self._run(kernels.gradients, kernels.COUNT, self.xb, self.h, self.k, self.dh, self.dk,
                  self.dy, n, self.grad)
        self._run(kernels.summarize, 6, self.grad, self.losses, n, index, stats, self.fault)

    def optimize(self, epochs=6, lr=3.e-4, *, audit=None):
        """Consume one on-policy batch. Optional audit receives its first Adam step."""
        if not self.valid or epochs < 1 or not isfinite(lr) or lr <= 0:
            raise ValueError("invalid optimization request")
        count = epochs * ((self.valid + self.batch - 1) // self.batch)
        stats = wp.empty((count, len(STATS)), dtype=wp.float32, device=self.device)
        index = 0
        for _ in range(epochs):
            self._shuffle()
            for start in range(0, self.valid, self.batch):
                n = min(self.batch, self.valid - start)
                self._backward(start, n, index, stats)
                self.steps += 1
                self._run(kernels.adam, kernels.COUNT, self.weights, self.m, self.v, self.grad,
                          stats, index, lr, 1 - 0.9**self.steps, 1 - 0.999**self.steps, self.fault)
                if audit is not None and index == 0:
                    self._check()
                    audit(self, n)
                index += 1
        self._check()
        self.valid = 0
        return dict(zip(STATS, stats.numpy().astype(float).mean(0).tolist(), strict=True))

    def save(self, path, identity):
        """Checkpoint for evaluation or exact optimizer continuation at batch boundaries."""
        self._check()
        with path.open("xb") as stream:
            np.savez(stream, identity=identity, weights=self.weights.numpy(),
                     m=self.m.numpy(), v=self.v.numpy(), seeds=self.seeds,
                     counters=[self.samples, self.shuffled, self.steps])
        return digest(path)

    def restore(self, path, expected, identity):
        if digest(path) != expected:
            raise ValueError("checkpoint digest mismatch")
        with np.load(path, allow_pickle=False) as state:
            if state["identity"].item() != identity:
                raise ValueError("wrong physical seal")
            seeds, counters = state["seeds"], state["counters"]
            validate_seeds(seeds)
            if (tuple(seeds) != self.seeds or counters.shape != (3,)
                    or counters.dtype.kind not in "iu"
                    or (counters < 0).any() or (counters > MAX_COUNTER).any()):
                raise ValueError("invalid RNG or optimizer state")
            arrays = [state[key] for key in ("weights", "m", "v")]
            if any(a.shape != (kernels.COUNT,) or a.dtype != np.float32
                   or not np.isfinite(a).all() for a in arrays) or (arrays[2] < 0).any():
                raise ValueError("invalid parameter or optimizer array")
            for dest, a in zip((self.weights, self.m, self.v), arrays, strict=True):
                dest.assign(a)
            self.samples, self.shuffled, self.steps = map(int, counters)
        self.begin()
