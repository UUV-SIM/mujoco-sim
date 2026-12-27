"""Small mathematical and IPC fixtures. No scene, rollout or optimizer run."""

import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.standard_valve_ppo import model
from tools.standard_valve_ppo.workers import Worlds


class Probe:
    action_dim = 1
    action_dt = 1.0

    def reset(self, seed):
        self.seed = seed
        return [seed, os.getpid(), int(os.environ["OPENBLAS_NUM_THREADS"])]

    def step(self, a):
        return [self.seed], 0.0, False, True, {}

    def close(self):
        pass


class ValveTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(24)
        self.net = model.initialize(3, 2, self.rng, width=4)
        self.x = self.rng.normal(size=(5, 3))

    def test_isolated_resets_fail_stop(self):
        before = {c.pid for c in mp.active_children()}
        with self.assertRaisesRegex(RuntimeError, "reset required"):
            with Worlds(2, Probe) as pool:
                a, b = pool.call([("reset", 5), ("reset", 9)])
                self.assertNotEqual(a[1], b[1])
                self.assertEqual((a[2], b[2]), (1, 1))
                pool.call([("reset", 7), ("idle", None)])
                rows = pool.call([("step", [0])] * 2)
                self.assertEqual([r[0] for r in rows], [[7], [9]])
                pool.call([("step", [0])] * 2)
        self.assertEqual(before, {c.pid for c in mp.active_children()})
        with Worlds(1, Probe) as pool:
            self.assertEqual(pool.call([("reset", 1)])[0][0], 1)

    def test_timeout_bootstraps_without_reset_leakage(self):
        r = np.array([[1., 1.], [2., 2.], [100., 100.]])
        end = np.array([[False, False], [True, False], [False, False]])
        adv, ret = model.gae(r, np.ones_like(r), np.full_like(r, 4),
                             end, end[:, ::-1], 0.5, 0.8)
        np.testing.assert_allclose(adv, [[2.4, 3.2], [1, 3], [101, 101]])
        np.testing.assert_allclose(ret, adv + 1)

    def check_gradient(self, net, objective):
        grads = objective()[1]
        for w, g in zip(net, grads, strict=True):
            for idx in np.ndindex(w.shape):
                orig = w[idx]
                w[idx] = orig + 1e-6
                plus = objective()[0]
                w[idx] = orig - 1e-6
                minus = objective()[0]
                w[idx] = orig
                self.assertAlmostEqual((plus - minus) / 2e-6, g[idx], places=6)

    def test_clipped_signs_log_density_and_gradient(self):
        net = self.net[:7]
        mu = model.forward(net[:6], self.x)[0]
        z = self.rng.normal(size=mu.shape)
        logp = model.log_prob(mu, net[6], z)
        density = np.exp(-0.5 * ((z - mu) / 0.35)**2) / (np.sqrt(2*np.pi) * 0.35)
        np.testing.assert_allclose(np.exp(logp), (density / (1 - np.tanh(z)**2)).prod(1))
        self.assertTrue(np.isfinite(model.log_prob(mu, net[6], 100*z)).all())
        old = logp - np.log([1.4, 0.5, 1.5, 0.6, 1.1])
        adv = np.array([1, -1, -1, 1, -2])
        def objective():
            return model.policy_loss(net, self.x, z, old, adv)
        loss, _, frac, _ = objective()
        self.assertAlmostEqual(loss, -(1.2 - 0.8 - 1.5 + 0.6 - 2.2) / 5)
        self.assertEqual(frac, 0.8)
        self.check_gradient(net, objective)

    def test_value_gradient(self):
        net = self.net[7:]
        target = np.arange(5)
        self.check_gradient(net, lambda: model.value_loss(net, self.x, target))

    def test_inference_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.npz"
            sha = model.save(path, self.net, "seal")
            copy = model.load(path, sha, "seal", 3, 2)
            np.testing.assert_array_equal(model.forward(copy[:6], self.x)[0],
                                          model.forward(self.net[:6], self.x)[0])
            with self.assertRaisesRegex(ValueError, "normalization"):
                model.load(path, sha, "wrong", 3, 2)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "digest"):
                model.load(path, sha, "seal", 3, 2)

    def test_seed_partition_and_exhaustion(self):
        from tools.standard_valve_ppo.__main__ import seeds_for, validate_splits

        m = dict(physical=[0, 9999], smoke=[10000, 19999], train=[20000, 29999],
                 validation=[30000], held_out=[40000], optimizer_smoke=50000, optimizer_train=50001)
        validate_splits(m)
        with self.assertRaises(ValueError):
            validate_splits(dict(m, held_out=[30000]))
        self.assertEqual(seeds_for(20000, 29999, np.array([2, 1, 0])), [20006, 20004, 20002])
        with self.assertRaises(ValueError):
            seeds_for(20000, 20005, np.array([2, 1, 0]))

    def test_recycle_between_episodes(self):
        with Worlds(1, Probe) as pool:
            pid = pool.meta[0][0]
            for i in range(11):
                row, = pool.reset([i])
                self.assertEqual(row[0], i)
                self.assertEqual(row[1] == pid, i < 10)
                pool.call([("step", [0])])

    def test_idle_padding_has_no_effect_on_valid_advantages(self):
        rewards = np.array([[0., 1.], [2., 3.], [99., 4.]])
        term = np.array([[False, False], [False, False], [True, True]])
        trunc = np.array([[False, False], [True, False], [False, False]])
        value = np.ones_like(rewards)
        batched, _ = model.gae(rewards, value, value, term, trunc, .995, .95)
        for worker, length in enumerate([2, 3]):
            sl = np.s_[:length, worker:worker + 1]
            single, _ = model.gae(rewards[sl], value[sl], value[sl], term[sl], trunc[sl], .995, .95)
            np.testing.assert_allclose(batched[sl], single)
