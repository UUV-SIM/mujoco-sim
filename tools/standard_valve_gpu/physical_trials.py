"""Record feedback, adverse and optional same-command GPU trials at native resolution."""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

from .env import GPUValveEnv


def write(folder, name, data):
    (folder / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def trial(env, folder, cases, replay=None):
    folder.mkdir()
    seeds = [s for _, s in cases]
    obs = env.reset(seeds).numpy()
    p = env.plant
    m = p.solver.mjw_model
    write(folder, "setup.json", dict(
        cases=cases, starts=env.snapshot(), observation=obs.tolist(), device=env.device.name,
        worlds=p.data.nworld, gravity=m.opt.gravity.numpy().tolist(), cpu=p.solver.use_mujoco_cpu,
        collision=bool(m.opt.run_collision_detection), eq_active=p.data.eq_active.numpy().tolist(),
        graph=env.graph, dt=p.dt, friction=m.dof_frictionloss.numpy().tolist(),
        damping=m.dof_damping.numpy().tolist(), limits=m.jnt_range.numpy().tolist(),
        naconmax=p.data.naconmax, njmax=p.data.njmax, channels=list(p.model.actuator(i).name for i in range(8)),
        dtype=str(p.data.qpos.dtype), nbody=p.model.nbody, ngeom=p.model.ngeom,
        lag=p.constants.lag, inputs="feedback" if replay is None else "action replay"))
    histories = [[] for _ in seeds]
    if replay:
        for i, (mode, seed) in enumerate(cases):
            with (replay / f"{mode}-{seed}" / "actions.jsonl").open() as f:
                histories[i] = [json.loads(row)["action"] for row in f]
    logs = [[] for _ in seeds]
    traces = [[] for _ in seeds]
    active = np.ones(len(cases), dtype=bool)
    actions = wp.empty((len(cases), 3), dtype=float, device=env.device)
    for step in range(env.horizon):
        if replay:
            data = np.array([h[step] if step < len(h) else [0., 0., 0.] for h in histories], np.float32)
        else:
            data = env.reference_actions().numpy()
            for i, (mode, _) in enumerate(cases):
                if mode == "zero":
                    data[i] = 0.
                elif mode == "open":
                    data[i, 2] = -1.
        actions.assign(data)
        env.step(actions)
        infos = env.metrics()
        obs, rewards = env.obs.numpy(), env.reward.numpy()
        trace = env.trace.numpy()
        for i, info in enumerate(infos):
            if not active[i]:
                assert rewards[i] == 0 and info == finals[i]
                continue
            n = info["tick"] - step*100
            assert 0 < n <= 100
            traces[i].append(trace[i, :n].copy())
            logs[i].append(dict(info, reward=float(rewards[i]), observation=obs[i].tolist(),
                                action=data[i].tolist()))
        finals = infos
        active = env.active.numpy().astype(bool)
        if not active.any():
            break
    for i, (mode, seed) in enumerate(cases):
        name = f"{mode}-{seed}"
        write(folder, name+".json", logs[i])
        np.save(folder / (name+".npy"), np.concatenate(traces[i]))
        print(name, json.dumps(finals[i]), flush=True)
    write(folder, "results.json", finals)
    return all(row["success"] == (mode == "reference") and not row["unsafe"]
               for row, (mode, _) in zip(finals, cases, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", type=Path, help="CPU standard_valve_trials folder")
    args = parser.parse_args()
    args.output.mkdir()
    normal = [("reference", seed) for seed in (701, 702, 703)] + [("zero", 701), ("open", 701)]
    ok = True
    for fixture, cases in (("normal", normal), ("locked", [("locked", 701)]),
                           ("disabled", [("disabled", 701)])):
        env = GPUValveEnv(len(cases), fixture=fixture, trace=True)
        try:
            ok &= trial(env, args.output / fixture, cases)
            if args.replay:
                ok &= trial(env, args.output / (fixture+"-replay"), cases, args.replay)
        finally:
            env.close()
    if not ok:
        raise SystemExit("Unexpected outcome, inspect all trial files")


if __name__ == "__main__":
    main()
