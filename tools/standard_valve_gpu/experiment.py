"""Single-process synchronous Newton CUDA collection and PPO."""
from functools import partial
from time import perf_counter

import mujoco
import mujoco_warp
import newton
import numpy as np
import warp as wp

from . import evidence as ev
from .env import GPUValveEnv
from .learner import Learner, digest
from .physical_benchmark import measure


def collect(env, a, out, seeds, seen, label, policy, update, training, capture):
    start = perf_counter()
    a.begin()
    env.reset(seeds)
    reset = perf_counter()
    hashes = ev.initial_state(env, seeds, seen)
    events = [wp.Event(env.device, enable_timing=True) for _ in range(2)]
    stream = wp.get_stream(env.device)
    cold = env._capture is None
    first_step = None
    zero = wp.zeros_like(a.actions) if label == "zero" else None
    begin = perf_counter()
    stream.record_event(events[0])
    for step in range(1, env.horizon + 1):
        external = env.reference_actions() if label == "reference" else zero
        actions = a.act(env.obs, env.active, deterministic=not training, external=external)
        env.step(actions)
        a.record(env.reward, env.terminated, env.truncated)
        if cold and step == 1:
            wp.synchronize_device(env.device)
            first_step = perf_counter() - begin
        if capture and step in (14, 20, 24, 29):
            ev.snapshot(env, out, update, step, policy["sha256"])
    stream.record_event(events[1])
    wp.synchronize_device(env.device)
    wall = perf_counter() - begin
    elapsed = wp.get_event_elapsed_time(*events, synchronize=False) / 1000
    results = env.metrics()  # Includes the mandatory device error and overflow check.
    if env.active.numpy().any() or env._capture is None:
        raise RuntimeError("unfinished or uncaptured batch")
    mask = a.mask.numpy().reshape(env.horizon, -1)
    rewards = a.reward.numpy().reshape(mask.shape)
    ticks = np.array([r["physics_steps"] for r in results])
    decisions = (ticks + 99) // 100
    if (not np.array_equal(mask, np.arange(env.horizon)[:, None] < decisions)
            or np.any(rewards[mask == 0]) or not np.isfinite(rewards).all()
            or [r["seed"] for r in results] != seeds):
        raise RuntimeError("invalid padding, reward or terminal state")
    for i, row in enumerate(results):
        row.update(total_reward=float(rewards[:, i].sum(dtype=float)),
                   decisions=int(decisions[i]), update=update, policy=label)
    if capture:
        np.savez(out / f"actions-{update:04d}.npz", actions=a.commands.numpy(),
                 mask=mask, seeds=seeds, checkpoint_sha256=policy["sha256"])
    if not training:
        ev.trace(out, label, a, env.obs, False)
    with (out / "episodes.jsonl").open("a") as stream_out:
        for row in results:
            print(ev.encode(row), file=stream_out)
    return dict(**hashes, **ev.describe(results), label=label, update=update, policy=policy,
                reset_s=reset-start, start_check_s=begin-reset, collection_s=wall,
                first_action_with_capture_s=first_step, stream_s=elapsed,
                physics_steps=int(ticks.sum()), decisions=int(decisions.sum()),
                solver_ticks=env.worlds * env.horizon * 100, slots=env.worlds * env.horizon,
                trajectories=env.worlds, postprocess_s=perf_counter()-begin-wall)


def optimize(a, env, args, spec, entry):
    start = perf_counter()
    if a.prepare(env.obs) != entry["decisions"]:
        raise ValueError("transition count mismatch")
    audit = None
    if entry["update"] == 1:
        ev.trace(args.out, "first-rollout", a, env.obs, True)
        audit = partial(ev.audit_step, args.out, args.identity)
    before = perf_counter()
    entry.update(a.optimize(spec["epochs"], spec["lr"], audit=audit))
    wp.synchronize_device(a.device)
    entry.update(prepare_s=before-start, optimization_s=perf_counter()-before,
                 adam_steps=a.steps)
    return ev.checkpoint(args.out, entry["update"], a, args.identity)


def evaluate_policies(args, run, policies):
    if args.mode == "validation":
        return [(f"dev-{p['update']:04d}", p) for p in policies[1:]
                if p["update"] % 10 == 0 or p == policies[-1]]
    if not args.freeze or digest(args.freeze) != args.freeze_sha:
        raise ValueError("expected pinned validation decision")
    frozen = ev.read(args.freeze)
    if (frozen["manifest"] != digest(args.manifest) or frozen["identity"] != args.identity
            or frozen["run"] != run.name or frozen["initial"] != policies[0]
            or frozen["selected"] not in policies[1:]
            or frozen["validation"] != digest(args.freeze.parent / "updates.jsonl")):
        raise ValueError("invalid frozen decision")
    return [("zero", None), ("initial", policies[0]),
            ("reference", None), ("frozen", frozen["selected"])]


def run_experiment(args, start):
    plan = ev.read(args.manifest)
    ev.validate_manifest(plan)
    ev.verify_physics(args.seal, args.identity)
    spec = plan["runs"][args.run]
    training = args.mode == "train"
    out = args.out
    run = out.parent / args.run
    if training:
        if out != run:
            raise ValueError("output must be named for the training run")
        n = spec["worlds"]
        jobs = [("ppo", None)] * (len(spec["seeds"]) // n)
    else:
        n = len(plan[args.mode])
        if ev.read(run / "setup.json")["manifest"] != digest(args.manifest):
            raise ValueError("different seed manifest")
        policies = ev.rows(run / "policies.jsonl")
        if [p["update"] for p in policies] != list(range(1 + len(spec["seeds"]) // spec["worlds"])):
            raise ValueError("incomplete training run")
        jobs = evaluate_policies(args, run, policies)
    out.mkdir()
    dev = wp.get_device("cuda:0")
    initial = measure(dev)
    print("Preflight", initial, flush=True)
    env = GPUValveEnv(n, device=dev)
    try:
        data = env.plant.data
        if (env.plant.solver.use_mujoco_cpu or data.nworld != n or not env.graph
                or env.plant.dt != .002 or env.horizon != 75 or env.obs.shape != (n, 31)):
            raise RuntimeError("unexpected solver or timing")
        ready = measure(dev)
        # Conservative learner allowance on top of the assembled solver.
        if ready["gpu_free"] < .30 * ready["gpu_total"] + (1 << 30) + n * (96 << 10):
            raise MemoryError("insufficient learner headroom")
        a = Learner(n, env.horizon, max(128, 16*n) if training else n, spec["optimizer"], dev)
        versions = {p.__name__: p.__version__ for p in (newton, wp, mujoco, mujoco_warp, np)}
        before = measure(dev)
        setup = dict(worlds=n, device=dev.name, versions=versions, solver=type(env.plant.solver).__name__,
                     naconmax=data.naconmax, njmax=data.njmax, graph=env.graph,
                     cpu=env.plant.solver.use_mujoco_cpu, body_count=env.plant.rigid.body_count,
                     dt=env.plant.dt, batch=a.batch, preflight=initial, assembled=ready, allocated=before,
                     setup_s=perf_counter()-start, manifest=digest(args.manifest), identity=args.identity,
                     frozen=args.freeze_sha, run=args.run, mode=args.mode)
        ev.write(out / "setup.json", setup)
        current = ev.checkpoint(out, 0, a, args.identity) if training else None
        updates, seen = [], set()
        for index, (label, policy) in enumerate(jobs, 1):
            begin = perf_counter()
            if training:
                policy = current
                seeds = spec["seeds"][(index-1)*n:index*n]
            else:
                seeds = plan[args.mode]
                seen.clear()
                if policy:
                    a.restore(run / policy["file"], policy["sha256"], args.identity)
            update = index if training else (policy["update"] if policy else 0)
            entry = collect(env, a, out, seeds, seen, label, policy, update, training,
                            training and index % 10 == 0)
            if training:
                current = optimize(a, env, args, spec, entry)
                entry["after"] = current
            elif updates and updates[0]["qpos_sha256"] != entry["qpos_sha256"]:
                raise ValueError("unmatched evaluation starts")
            entry.update(memory=measure(dev), seconds=perf_counter()-begin)
            ev.write(out / "updates.jsonl", entry, append=True)
            updates.append(entry)
            print(ev.encode(entry), flush=True)
            ev.progress(index, len(jobs))
        if args.mode == "validation":
            ev.freeze(out, run, updates, args.manifest, args.identity)
    finally:
        env.close()
    final = measure(dev)
    seconds = perf_counter()-start
    totals = {k: sum(e[k] for e in updates) for k in
              ("physics_steps", "decisions", "slots", "solver_ticks", "trajectories",
               "collection_s", "reset_s", "stream_s", "success", "unsafe")}
    summary = dict(**totals, seconds=seconds, setup_s=setup["setup_s"], final=final,
                   updates=len(updates), decisions_s=totals["decisions"]/seconds,
                   physics_steps_s=totals["physics_steps"]/seconds,
                   updates_s=len(updates)/seconds, mode=args.mode)
    ev.write(out / "summary.json", summary)
    print(ev.encode(summary), flush=True)
