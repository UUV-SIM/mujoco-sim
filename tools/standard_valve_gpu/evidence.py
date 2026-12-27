"""Provenance, split validation and synchronized snapshots for CUDA PPO."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .learner import digest, validate_seeds


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))


def write(path, data, *, append=False):
    with path.open("a" if append else "x") as stream:
        print(encode(data), file=stream)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def progress(done, total):
    if shutil.which("dev-system"):
        subprocess.run(["dev-system", "progress", str(done), str(total)], timeout=30, check=False)


def verify_physics(seal, identity):
    """Pin the local approved source without loading or executing evidence code."""
    contents = seal.read_bytes()
    if sha256(contents).hexdigest() != identity:
        raise ValueError("wrong physical seal")
    # The reviewed seal can name the original checkout. Require exactly one
    # complete package there, then hash the actual local files we will run.
    names = ("dynamics.py", "env.py", "physical_assembly.py", "task.py")
    hashes = {}
    folders = set()
    for line in contents.decode().splitlines():
        sha, filename = line.split(maxsplit=1)
        path = Path(filename)
        if path.parent.parts[-2:] != ("tools", "standard_valve_gpu") or path.name not in names:
            continue
        if path.name in hashes:
            raise ValueError(f"duplicate physical module {path.name}")
        folders.add(path.parent)
        hashes[path.name] = sha
    if len(folders) != 1:
        raise ValueError("expected a single sealed physics directory")
    for name in names:
        if digest(Path(__file__).resolve().with_name(name)) != hashes.get(name):
            raise ValueError(f"modified physical module {name}")


def validate_manifest(plan):
    groups = [plan["validation"], plan["held_out"]]
    for spec in plan["runs"].values():
        groups.extend([spec["optimizer"], spec["seeds"]])
    if any(type(group) is not list or not group for group in groups):
        raise ValueError("expected nonempty seed lists")
    validate_seeds(*groups)
    if min(map(min, groups)) < 400000000 or len(plan["held_out"]) < 32:
        raise ValueError("reserved seed or short evaluation set")
    for spec in plan["runs"].values():
        n = spec["worlds"]
        if (type(n) is not int or not 1 <= n <= 4096 or len(spec["seeds"]) % n
                or len(spec["optimizer"]) != 3):
            raise ValueError("invalid world or stream allocation")


def initial_state(env, seeds, seen):
    from .physical_assembly import VALVE, spawn

    q = env.plant.data.qpos.numpy()
    generated = np.array([spawn(s)[1] for s in seeds])
    actual = np.ascontiguousarray(q[:, :3])
    if (not np.array_equal(actual, (generated - VALVE).astype("f"))
            or np.any(q[:, 16]) or np.any(q[:, 13] < .013)):
        raise ValueError("unexpected reset")
    before = len(seen)
    seen.update(row.tobytes() for row in actual)
    if len(seen) - before != len(seeds):
        raise ValueError("duplicate initial positions")
    return dict(seeds_sha256=sha256(encode(seeds).encode()).hexdigest(),
                generated_xyz_sha256=sha256(generated.tobytes()).hexdigest(),
                qpos_sha256=sha256(q.tobytes()).hexdigest())


def snapshot(env, out, update, step, checkpoint):
    worlds = env.snapshot()
    active = env.active.numpy().astype(bool)
    for i, world in enumerate(worlds):
        if (world["env_id"] != i or world["seed"] != env.seeds[i]
                or (active[i] and world["tick"] != step * 100)):
            raise ValueError("invalid snapshot boundary")
        world.update(active=bool(active[i]), valid=True)
    q = np.array([w["quat_wxyz"] for w in worlds])
    tip = np.array([.319, -.092, -.077])
    cross = np.cross(q[:, 1:], tip)
    offset = tip + 2 * (q[:, :1] * cross + np.cross(q[:, 1:], cross))
    measured = np.array([w["tip_m"] for w in worlds]) - np.array([w["position_m"] for w in worlds])
    error = np.linalg.norm(measured - offset, axis=1).max()
    if not error < .0002 or not np.allclose(np.linalg.norm(q, axis=1), 1., atol=1.e-5):
        raise ValueError("invalid pose or tip")
    collection = f"{out.name}-{update:04d}-{step:02d}"
    data = dict(run_id=out.name, collection_id=collection, update=update, vector_step=step,
                dt=env.plant.dt, checkpoint_sha256=checkpoint, worlds=worlds,
                source="Newton SolverMuJoCo CUDA PPO training, post-action",
                tip_error_max_m=float(error), active=int(active.sum()),
                bilateral=sum(w["bilateral"] and w["active"] for w in worlds),
                angle_std_rad=float(np.std([w["valve_rad"] for w in worlds])))
    write(out / f"{collection}.json", data)
    del data["worlds"]
    write(out / "captures.jsonl", data, append=True)


def checkpoint(out, update, learner, identity):
    path = out / f"policy-{update:04d}.npz"
    spec = dict(update=update, file=path.name, sha256=learner.save(path, identity))
    write(out / "policies.jsonl", spec, append=True)
    return spec


def trace(out, label, a, last_obs, training):
    data = {k: getattr(a, k).numpy() for k in ("x", "commands", "reward", "mask", "end", "timeout")}
    if training:
        data.update({k: getattr(a, k).numpy() for k in
                     ("z", "logp", "values", "adv", "normalized", "target")})
    np.savez(out / f"{label}.npz", **data, last_obs=last_obs.numpy())


def audit_step(out, identity, a, n):
    path = out / "after-first-minibatch.npz"
    write(out / "audit.json", dict(sha256=a.save(path, identity), n=n, valid=a.valid))
    np.savez(out / "first-minibatch.npz", order=a.order.numpy()[:a.valid],
             grad=a.grad.numpy(), losses=a.losses.numpy()[:n])


def describe(results):
    return dict(success=sum(r["success"] for r in results), unsafe=sum(r["unsafe"] for r in results),
                mean_return=float(np.mean([r["total_reward"] for r in results])),
                mean_angle=float(np.mean([r["angle_deg"] for r in results])),
                peak_force=max(r["peak_force_n"] for r in results),
                bilateral=sum(r["bilateral_s"] > 0 for r in results))


def freeze(out, run, entries, manifest, identity):
    winner = max(entries, key=lambda r: (r["success"], -r["unsafe"], r["mean_return"], -r["update"]))
    write(out / "frozen.json", dict(run=run.name, identity=identity, manifest=digest(manifest),
                                   initial=rows(run / "policies.jsonl")[0], selected=winner["policy"],
                                   validation=digest(out / "updates.jsonl")))
