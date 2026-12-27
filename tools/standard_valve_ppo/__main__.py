"""Train or replay deterministic policies. Run as python -m tools.standard_valve_ppo."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from . import model
from .workers import Worlds


def record(file, **row):
    with file.open("a") as out:
        print(json.dumps(row, allow_nan=False, sort_keys=True), file=out)


def report(done, total):
    if shutil.which("dev-system"):
        subprocess.run(["dev-system", "progress", str(done), str(total)], check=False, timeout=30)


def observations(rows):
    x = np.asarray(rows, dtype=float)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("invalid observations")
    return x


def seeds_for(start, stop, episodes):
    seeds = start + np.arange(len(episodes)) + episodes * len(episodes)
    if seeds.max() > stop or seeds.min() < start:
        raise ValueError("reset seed allocation exhausted")
    return seeds.tolist()


def train(pool, args, manifest):
    out = args.out
    n = pool.count
    lo, hi = manifest[args.mode]
    episodes = np.zeros(n, dtype=int)
    seeds = seeds_for(lo, hi, episodes)
    x = observations(pool.reset(seeds))
    streams = np.random.SeedSequence(manifest["optimizer_" + args.mode]).spawn(3)
    init, sample, shuffle = map(np.random.default_rng, streams)
    net = model.initialize(x.shape[1], pool.actions, init, sigma=args.sigma)
    optimizers = model.Adam(net[:7]), model.Adam(net[7:])
    totals = np.zeros(n)
    physics = steps = 0

    def checkpoint(update):
        path = out / f"policy-{update:05d}.npz"
        sha = model.save(path, net, args.identity)
        record(out / "policies.jsonl", update=update, name=path.name, sha256=sha)

    checkpoint(0)
    for update in range(1, args.updates + 1):
        start = perf_counter()
        if update > 1:
            seeds = seeds_for(lo, hi, episodes)
            x = observations(pool.reset(seeds))
        batch, angles, contacts = [], [], []
        totals.fill(0)
        active = np.ones(n, dtype=bool)
        while active.any():
            mu = model.forward(net[:6], x)[0]
            z = mu + np.exp(net[6]) * sample.standard_normal(mu.shape)
            logp = model.log_prob(mu, net[6], z)
            results = pool.call([("step", a) if on else ("idle", None)
                                 for a, on in zip(np.tanh(z), active)])
            next_x = x.copy()
            rew = np.zeros(n)
            term = ~active
            trunc = np.zeros(n, dtype=bool)
            steps += int(active.sum())
            for i in np.flatnonzero(active):
                obs, rew[i], term[i], trunc[i], info, _ = results[i]
                next_x[i] = observations([obs])[0]
                totals[i] += rew[i]
                angles.append(info["angle_deg"])
                contacts.append(info["bilateral"])
                if term[i] or trunc[i]:
                    physics += info["physics_steps"]
                    record(out / "episodes.jsonl", update=update, transitions=steps,
                           worker=int(i), seed=seeds[i], total_reward=totals[i], info=info,
                           terminated=bool(term[i]), truncated=bool(trunc[i]))
                    episodes[i] += 1
            value = model.forward(net[7:], x)[0][:, 0]
            bootstrap = model.forward(net[7:], next_x)[0][:, 0]
            batch.append((x, z, logp, rew, value, bootstrap, term, trunc, active))
            active = ~(term | trunc)
            x = next_x
        xs, zs, lp, r, v, vn, end, limit, mask = map(np.stack, zip(*batch))
        adv, target = model.gae(r * args.reward_scale, v, vn, end, limit, args.gamma, args.lam)
        data = (xs[mask], zs[mask], lp[mask], adv[mask], target[mask])
        stats = model.optimize(net, optimizers, data, shuffle, args.epochs, args.batch, args.lr)
        if update % args.save_every == 0 or update == args.updates:
            checkpoint(update)
        record(out / "updates.jsonl", update=update, transitions=steps, physics_steps=physics,
               seconds=perf_counter() - start, episodes=int(episodes.sum()),
               reward_mean=r[mask].mean(), max_angle_deg=float(max(angles)),
               contact_fraction=np.mean(contacts), std=np.exp(net[6]).tolist(), **stats)
        if update % max(1, args.updates // 100) == 0 or update == args.updates:
            report(update, args.updates)
    return steps, physics


def evaluate(pool, args, manifest):
    out = args.out
    seeds = manifest[args.mode]
    steps = physics = 0
    policies = json.loads(args.policies.read_text())
    if not policies or any(not name.isidentifier() for name in policies):
        raise ValueError("expected nonempty mapping with simple policy identifiers")
    for index, (label, spec) in enumerate(policies.items()):
        for offset in range(0, len(seeds), pool.count):
            group = seeds[offset:offset + pool.count]
            rows = pool.reset(group)
            x = observations(rows[:len(group)])
            if label not in ("zero", "reference"):
                net = model.load(Path(spec["path"]), spec["sha256"], args.identity, x.shape[1], pool.actions)
            active = np.ones(len(group), dtype=bool)
            totals = np.zeros(len(group))
            def snapshots():
                return pool.call([("snapshot", None) if on else ("idle", None) for on in active]
                                 + [("idle", None)] * (pool.count - len(group)))

            history = [[snap] for snap in snapshots()[:len(group)]]
            while active.any():
                if label == "reference":
                    actions = [None] * len(group)
                elif label == "zero":
                    actions = np.zeros((len(group), pool.actions))
                else:
                    actions = np.tanh(model.forward(net[:6], x)[0])
                requests = [("step", a) if on else ("idle", None) for a, on in zip(actions, active)]
                results = pool.call(requests + [("idle", None)] * (pool.count - len(group)))
                frames = snapshots()
                for i in np.flatnonzero(active):
                    history[i].append(frames[i])
                    obs, reward, term, trunc, info, action = results[i]
                    totals[i] += reward
                    steps += 1
                    record(out / "trace.jsonl", policy=label, seed=group[i], x=x[i].tolist(),
                           action=action.tolist(), reward=reward, info=info)
                    x[i] = observations([obs])[0]
                    if term or trunc:
                        fields = ("tick", "qpos", "qvel", "position_m", "tip_m")
                        state = dict(zip(fields, map(np.stack, zip(*history[i])), strict=True))
                        state["time_s"] = state["tick"] * 0.002
                        np.savez_compressed(out / f"{label}-{group[i]}.npz", **state)
                        active[i] = False
                        physics += info["physics_steps"]
                        record(out / "episodes.jsonl", policy=label, seed=group[i], info=info,
                               terminated=term, truncated=trunc, total_reward=totals[i])
            report(index * len(seeds) + offset + len(group), len(seeds) * len(policies))
    return steps, physics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "smoke", "validation", "held_out"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--identity", required=True, help="verified physical seal SHA-256")
    parser.add_argument("--policies", type=Path, help="frozen evaluation specifications")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--sigma", type=float, default=0.35)
    parser.add_argument("--reward-scale", type=float, default=1.0)
    args = parser.parse_args()
    if min(args.workers, args.updates, args.batch, args.epochs, args.save_every,
           args.lr, args.sigma, args.reward_scale) <= 0 or not 0 <= args.gamma <= 1 or not 0 <= args.lam <= 1:
        parser.error("invalid rollout or optimizer parameters")
    training = args.mode in ("train", "smoke")
    if training == bool(args.policies):
        parser.error("only evaluation requires --policies")
    manifest = json.loads(args.manifest.read_text())
    validate_splits(manifest)
    args.out.mkdir()
    start = perf_counter()
    record(args.out / "run.jsonl", command=[sys.executable, "-m", __package__, *sys.argv[1:]],
           manifest=model.digest(args.manifest), policies=model.digest(args.policies) if args.policies else None)
    with Worlds(args.workers) as pool:
        record(args.out / "run.jsonl", workers=pool.meta)
        steps, physics = (train if training else evaluate)(pool, args, manifest)
    duration = perf_counter() - start
    result = dict(seconds=duration, transitions=steps, physics_steps=physics,
                  transitions_s=steps / duration, physics_steps_s=physics / duration)
    record(args.out / "run.jsonl", **result)
    print(json.dumps(result))


def validate_splits(manifest):
    last = -1
    for name in ("physical", "smoke", "train"):
        low, high = manifest[name]
        if low <= last or high < low or (name != "physical" and low < 10000):
            raise ValueError("invalid seed interval")
        last = high
    rest = manifest["validation"] + manifest["held_out"] + [
        manifest["optimizer_smoke"], manifest["optimizer_train"]]
    if min(rest) <= last or len(set(rest)) != len(rest) or not manifest["held_out"] or not manifest["validation"]:
        raise ValueError("overlapping or empty evaluation splits")


if __name__ == "__main__":
    main()
