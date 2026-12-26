"""Tiny synthetic CUDA checks. No simulator imports or physics launches."""
import numpy as np
import pytest

from tools.standard_valve_ppo import model

wp = pytest.importorskip("warp")

from tools.standard_valve_gpu import ppo_kernels as kernels
from tools.standard_valve_gpu.learner import Learner, digest, validate_seeds


def test_strict_seeds():
    validate_seeds([0, np.int64(1)], [2, 3])
    for bad in (-1, 0.0, 7.5, True, np.bool_(False), "5", None, 2**31):
        with pytest.raises(ValueError, match="integer"):
            validate_seeds([1, 1], [bad])
    for groups in (([2], [2]), ([1, 2, 1],), ([],)):
        with pytest.raises(ValueError):
            validate_seeds(*groups)


@pytest.fixture
def agent():
    if not wp.is_cuda_available():
        pytest.skip("requires CUDA")
    a = Learner(5, 4, 7, (301, 302, 303))
    print("CUDA fixture", a.device, a.device.name, wp.__version__, np.__version__)
    return a


def unpack(flat):
    template = model.initialize(31, 3, np.random.default_rng(0))
    fields = np.split(flat.astype(float), np.cumsum([v.size for v in template])[:-1])
    return [a.reshape(b.shape) for a, b in zip(fields, template, strict=True)]


def flatten(arrays):
    return np.concatenate([a.ravel() for a in arrays])


def check(label, actual, expected, tol=4e-6):
    error = np.max(np.abs(actual - expected))
    print(label, "max abs", float(error))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tol)


def collect(a, *, deterministic=False, fault=None):
    def gpu(array):
        return wp.array(array, device=a.device)

    rng = np.random.default_rng(5)
    x = rng.uniform(-1, 1, (5, 5, 31)).astype("f")
    rewards = rng.normal(size=(4, 5)).astype("f")
    lengths = np.array([1, 2, 4, 3, 4])
    a.begin()
    for t in range(4):
        mask = t < lengths
        end = (t + 1 == lengths) & (lengths < 4)
        timeout = (t + 1 == lengths) & (lengths == 4)
        if fault == "reactivate" and t == 3:
            mask[0] = timeout[0] = True
        if fault == "overlap" and t == 3:
            end |= timeout
        if fault == "nan":
            rewards[0, 0] = np.nan
        # Deliberately poison padding rewards to expose leakage.
        rewards[t, ~mask] = 1000.0
        a.act(gpu(x[t]), gpu(mask.astype("i")), deterministic=deterministic)
        a.record(gpu(rewards[t]), gpu(end.astype("i")), gpu(timeout.astype("i")))
    return gpu(x[-1])


def test_rollout(agent):
    a = agent
    last = collect(a)
    assert a.prepare(last) == 14
    net = unpack(a.weights.numpy())
    x = a.x.numpy().astype(float)
    z = a.z.numpy().astype(float)
    mu = model.forward(net[:6], x)[0]
    v = model.forward(net[7:], np.vstack([x, last.numpy()]))[0].ravel()
    check("value", a.values.numpy(), v)
    check("action", a.commands.numpy(), np.tanh(z))
    check("log prob", a.logp.numpy(), model.log_prob(mu, net[6], z))
    assert np.unique(z, axis=0).shape[0] == len(z)
    mask = a.mask.numpy().astype(bool)
    adv, target = model.gae(a.reward.numpy().reshape(4, 5), v[:-5].reshape(4, 5),
                            v[5:].reshape(4, 5), a.end.numpy().astype(bool).reshape(4, 5),
                            a.timeout.numpy().astype(bool).reshape(4, 5), .995, .95)
    for label, gpu, ref in (("GAE", a.adv, adv), ("target", a.target, target)):
        check(label, gpu.numpy(), np.where(mask, ref.ravel(), 0.))
    valid = adv.ravel()[mask]
    check("normalized", a.normalized.numpy()[mask], (valid - valid.mean()) / (valid.std() + 1e-8))
    a._shuffle()
    idx = a.order.numpy()[:14]
    np.testing.assert_array_equal(np.sort(idx), np.flatnonzero(mask))
    assert not np.array_equal(idx, np.sort(idx))


def test_clipped_gradients(agent):
    a = agent
    a.prepare(collect(a))
    net = unpack(a.weights.numpy())
    idx = np.flatnonzero(a.mask.numpy())[:7]
    a.order.assign(np.resize(idx, a.order.shape).astype("i"))
    x = a.x.numpy().astype(float)[idx]
    latent = a.z.numpy()
    latent[idx[-1]] = [9., -10., 8.]  # saturated action
    a.z.assign(latent)
    z = latent[idx].astype(float)
    adv = np.array([1., -1., 1., -1., 1., -1., 1.])
    advantages = a.normalized.numpy()
    advantages[idx] = adv
    a.normalized.assign(advantages)
    mu = model.forward(net[:6], x)[0]
    old = a.logp.numpy()
    old[idx] = model.log_prob(mu, net[6], z) - np.log([1.5, .5, .5, 1.5, 1., 1., 2.])
    a.logp.assign(old)
    target = a.target.numpy()[idx].astype(float)
    stats = wp.empty((1, 6), device=a.device)
    a._backward(0, 7, 0, stats)
    a._check()
    pl, pg, frac, kl = model.policy_loss(net[:7], x, z, old[idx], adv)
    vl, vg = model.value_loss(net[7:], x, target)
    check("clipped stats", stats.numpy()[0], np.array([pl, vl, frac, kl,
          np.linalg.norm(flatten(pg)), np.linalg.norm(flatten(vg))]), 5.e-5)
    check("all derivatives", a.grad.numpy(), flatten(pg + vg))
    assert not a.dy.numpy()[[0, 1, 6]][:, [0, 1, 2, 4, 5, 6]].any()
    assert a.dy.numpy()[2:6, :3].any(axis=1).all()

    def loss(params):
        p = unpack(params)
        return (model.policy_loss(p[:7], x, z, old[idx], adv)[0]
                + model.value_loss(p[7:], x, target)[0])

    rng = np.random.default_rng(7)
    w = a.weights.numpy().astype(float)
    for start, end in ((0, kernels.LOG_STD), (kernels.LOG_STD, kernels.CRITIC),
                       (kernels.CRITIC, kernels.COUNT)):
        direction = np.zeros_like(w)
        direction[start:end] = rng.normal(size=end - start)
        direction /= np.linalg.norm(direction)
        finite = (loss(w + 1.e-5 * direction) - loss(w - 1.e-5 * direction)) / 2.e-5
        check("directional finite difference", a.grad.numpy() @ direction, finite)


def test_adam_and_restore(agent, tmp_path):
    a = agent
    net = unpack(a.weights.numpy())
    actor, critic = model.Adam(net[:7]), model.Adam(net[7:])
    for step in range(2):
        a.prepare(collect(a))
        stats = a.optimize(epochs=1)
        order = a.order.numpy()[:14]
        x, z, lp, adv, target = [v.numpy().astype(float)
                                 for v in (a.x, a.z, a.logp, a.normalized, a.target)]
        inputs = []
        for i in np.split(order, 2):
            pl, pg, frac, kl = model.policy_loss(net[:7], x[i], z[i], lp[i], adv[i])
            vl, vg = model.value_loss(net[7:], x[i], target[i])
            pn = actor.step(net[:7], pg, 3.e-4)
            vn = critic.step(net[7:], vg, 9.e-4)
            inputs.append([pl, vl, frac, kl, pn, vn])
        check("minibatch stats", np.array(list(stats.values())), np.mean(inputs, axis=0), 2.e-5)
        check("Adam weights", a.weights.numpy(), flatten(net))
        check("Adam m", a.m.numpy(), flatten(actor.m + critic.m))
        check("Adam v", a.v.numpy(), flatten(actor.v + critic.v))
        if step == 0:
            path = tmp_path / "resume.npz"
            sha = a.save(path, "synthetic")
    b = Learner(5, 4, 7, a.seeds)
    b.restore(path, sha, "synthetic")
    b.prepare(collect(b))
    assert b.optimize(epochs=1) == stats
    assert b.steps == a.steps == 4
    for key in ("weights", "m", "v", "z", "commands", "logp", "grad"):
        np.testing.assert_array_equal(getattr(b, key).numpy(), getattr(a, key).numpy())
    np.testing.assert_array_equal(b.order.numpy()[:14], order)
    with pytest.raises(ValueError, match="seal"):
        b.restore(path, sha, "wrong")
    with pytest.raises(ValueError, match="digest"):
        b.restore(path, "0"*64, "synthetic")
    with np.load(path) as f:
        arrays = dict(f)
    arrays["weights"][0] = np.nan
    broken = tmp_path / "broken.npz"
    np.savez(broken, **arrays)
    with pytest.raises(ValueError, match="invalid parameter"):
        b.restore(broken, digest(broken), "synthetic")


def test_faults(agent):
    a = agent
    with pytest.raises(ValueError, match="CUDA"):
        Learner(5, 4, 7, a.seeds, device="cpu")
    for fault in ("overlap", "nan", "reactivate"):
        with pytest.raises(FloatingPointError):
            a.prepare(collect(a, fault=fault))
    with pytest.raises(RuntimeError):
        a.prepare(collect(a, deterministic=True))
    assert a.samples == 60
    mu = model.forward(unpack(a.weights.numpy())[:6], a.x.numpy().astype(float))[0]
    check("deterministic", a.commands.numpy(), np.tanh(mu))
    a.prepare(collect(a))
    a.logp.fill_(-1.e10)
    with pytest.raises(FloatingPointError):
        a.optimize(epochs=1)


def test_partial_batch(agent):
    a = Learner(5, 4, 6, agent.seeds)
    a.prepare(collect(a))
    captured = []

    def audit(learner, n):
        captured.append((n, learner.steps, learner.grad.numpy().copy()))

    a.optimize(epochs=1, audit=audit)
    assert a.steps == 3
    assert len(captured) == 1 and captured[0][:2] == (6, 1)
    assert np.isfinite(captured[0][2]).all()
    with pytest.raises(ValueError):
        a.optimize(epochs=1)


def test_pinned_paths(tmp_path):
    from tools.standard_valve_gpu import evidence

    folder = evidence.Path(evidence.__file__).parent
    seal = tmp_path / "manifest"
    modules = [folder / name for name in ("dynamics.py", "env.py", "task.py", "physical_assembly.py")]
    entries = [f"{digest(path)}  {path}" for path in modules]
    entries.append(f"{'0'*64}  {tmp_path / 'env.py'}")
    seal.write_text("\n".join(entries))
    evidence.verify_physics(seal, digest(seal))
    seal.write_text("\n".join(entries[1:]))
    with pytest.raises(ValueError, match="modified"):
        evidence.verify_physics(seal, digest(seal))


def test_relocated_physics_requires_one_exact_package(tmp_path):
    from tools.standard_valve_gpu import evidence

    folder = evidence.Path(evidence.__file__).parent
    names = ("dynamics.py", "env.py", "task.py", "physical_assembly.py")
    entries = [f"{digest(folder / name)}  /old/tools/standard_valve_gpu/{name}" for name in names]
    seal = tmp_path / "manifest"
    seal.write_text("\n".join(entries))
    identity = digest(seal)
    evidence.verify_physics(seal, identity)
    for invalid in (entries + [entries[0]], [entries[0].replace("/old/", "/other/"), *entries[1:]],
                    ["0" * 64 + entries[0][64:], *entries[1:]]):
        seal.write_text("\n".join(invalid))
        with pytest.raises(ValueError, match="wrong physical seal"):
            evidence.verify_physics(seal, identity)
        with pytest.raises(ValueError):
            evidence.verify_physics(seal, digest(seal))
