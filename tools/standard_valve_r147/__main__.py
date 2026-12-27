"""Run a deterministic checkpoint or train PPO with the resident R147 hull."""

import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter


def provenance(base, precision="fp64"):
    """Give new checkpoints a distinct, path-independent transfer identity."""
    from tools.standard_valve_gpu import evidence as ev
    from uuv_mujoco.physics import r147

    root = Path(__file__).resolve().parents[2]
    paths = [*Path(__file__).parent.glob("*.py"),
             *(root / "tools/standard_valve_gpu").glob("*.py"),
             root / "tools/standard_valve_ppo/model.py",
             root / "uuv_mujoco/subsea/standard_valve.py",
             root / "uuv_mujoco/subsea/scene.py"]
    paths.extend(root / f"uuv_mujoco/physics/{name}.py"
                 for name in ("r147", "warp_r147", "warp_vehicle_hull", "warp_arm", "newton_cuda_step",
                              "newton_mujoco_step"))
    sources = {str(p.resolve().relative_to(root)): ev.digest(p) for p in paths}
    binding = dict(hull="standard-valve-r147", base=base, precision=precision,
                   model=r147.MANIFEST, sources=sources)
    return dict(**binding, identity=sha256(ev.encode(binding).encode()).hexdigest())


def run(args):
    """Verify provenance and collect the requested rollout or PPO updates."""
    import mujoco
    import mujoco_warp
    import newton
    import numpy as np
    import warp as wp

    from tools.standard_valve_gpu import evidence as ev
    from tools.standard_valve_gpu.experiment import collect, optimize
    from tools.standard_valve_gpu.learner import Learner
    from tools.standard_valve_gpu.physical_benchmark import measure
    from .env import CalibratedValveEnv, check_headroom

    start = perf_counter()
    plan = ev.read(args.manifest)
    ev.validate_manifest(plan)
    ev.verify_physics(args.seal, args.identity)
    spec = plan["runs"][args.run]
    training = args.mode == "train"
    n = spec["worlds"] if training else len(plan[args.split])
    evidence = provenance(args.identity, args.precision)
    identity = evidence["identity"]
    if not training:
        source = args.identity if args.source == "direct" else identity
        if ev.digest(args.policy) != args.sha256:
            raise ValueError("Checkpoint digest mismatch")
    args.out.mkdir()
    env = CalibratedValveEnv(n, precision=args.precision)
    try:
        check_headroom(env.device, n, learner=True)
        a = Learner(n, env.horizon, max(128, 16*n) if training else n, spec["optimizer"], env.device)
        if training:
            policy = ev.checkpoint(args.out, 0, a, identity)
            config = SimpleNamespace(out=args.out, identity=identity)
            batches = len(spec["seeds"]) // n
        else:
            a.restore(args.policy, args.sha256, source)
            policy = dict(file=args.policy.name, sha256=args.sha256, identity=source)
            batches = 1
        versions = {m.__name__: m.__version__ for m in (newton, wp, mujoco, mujoco_warp, np)}
        ev.write(args.out / "setup.json", dict(
            **evidence, mode=args.mode, run=args.run, manifest=ev.digest(args.manifest),
            split="train" if training else args.split, policy=policy, versions=versions,
            device=env.device.name, worlds=n, batch=a.batch, graph=env.graph,
            solver=type(env.plant.solver).__name__, dt=env.plant.dt, allocated=measure(env.device),
            setup_s=perf_counter()-start))
        seen = set()
        for index in range(batches):
            seeds = spec["seeds"][index*n:(index+1)*n] if training else plan[args.split]
            update = index+1 if training else 0
            entry = collect(env, a, args.out, seeds, seen, "ppo" if training else "frozen",
                            policy, update, training, False)
            if training:
                policy = optimize(a, env, config, spec, entry)
                entry["after"] = policy
            entry.update(identity=identity, memory=measure(env.device))
            ev.write(args.out / "updates.jsonl", entry, append=True)
            print(ev.encode(entry), flush=True)
            ev.progress(index+1, batches)
    finally:
        env.close()


def main():
    """Parse the explicit calibrated training or checkpoint command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--seal", type=Path, required=True, help="Reviewed base GPU physics seal")
    parser.add_argument("--identity", required=True, help="SHA-256 of the base seal")
    parser.add_argument("--precision", choices=("fp64", "mixed"), default="fp64",
                        help="Full FP64 (default) or experimental FP32 panel arithmetic")
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("train").add_argument("out", type=Path)
    rollout = modes.add_parser("rollout")
    rollout.add_argument("out", type=Path)
    rollout.add_argument("--source", choices=("direct", "calibrated"), required=True)
    rollout.add_argument("--policy", type=Path, required=True)
    rollout.add_argument("--sha256", required=True)
    rollout.add_argument("--split", choices=("validation", "held_out"), required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
