"""Run finite reference and adverse trials with policy and native-rate traces."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .standard_valve import ValveEnv


class _TraceEnv(ValveEnv):
    """Observe the same callback after scoring. No changes to commands or physics."""

    def _sample(self):
        super()._sample()
        self.trace.writerow((self.plant.tick, self.angle, *self.loads, self.load, self.bilateral,
                             self.score.covered, self.score.gap, self.score.hold, self.stroke[0],
                             self.score.retreat(self.plant.position[0]), self.fault))


def trial(output, seed, mode):
    folder = output / f"{mode}-{seed}"
    folder.mkdir()
    env = _TraceEnv(fixture=mode if mode in ("locked", "disabled") else "normal")
    try:
        start = perf_counter()
        obs = env.reset(seed)
        setup_s = perf_counter() - start
        p = env.plant
        metadata = dict(p.identity, start=p.position.tolist(), gravity=p.model.opt.gravity.tolist(),
                        lag_factor=float(p.runtime.direct_forces._lag), axes=p.axes.tolist(),
                        channels=list(p.channels), limit_n=p.scene.hull.max_force,
                        config=p.config.wire(), obs_names=env.observation_names,
                        reset_obs=obs.tolist(), action_names=env.action_names)
        (folder / "setup.json").write_text(json.dumps(metadata, allow_nan=False, indent=2))
        total = 0.
        with (folder / "actions.jsonl").open("x") as actions, (folder / "ticks.csv").open("x") as ticks:
            env.trace = csv.writer(ticks)
            env.trace.writerow(("tick", "angle_deg", "left_n", "right_n", "total_n", "bilateral",
                                "coverage_deg", "gap_ticks", "hold_ticks", "stroke_m", "retreat_m", "fault"))
            start = perf_counter()
            while not env.done:
                action = np.zeros(env.action_dim) if mode == "zero" else env.reference_action()
                if mode == "open":
                    action[2] = -1.
                obs, reward, terminated, truncated, info = env.step(action)
                total += reward
                row = dict(info, reward=reward, action=action.tolist(), observation=obs.tolist(),
                           terminated=terminated, truncated=truncated)
                print(json.dumps(row, allow_nan=False), file=actions)
            wall = perf_counter() - start
        summary = dict(info, mode=mode, setup_s=setup_s, traced_wall_s=wall,
                       action_steps=env.steps, episode_return=total)
        (folder / "result.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
        return summary
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[701, 702, 703])
    parser.add_argument("--negative-seed", type=int, default=701)
    args = parser.parse_args()
    args.output.mkdir()
    cases = [("reference", seed) for seed in args.seeds]
    cases.extend((mode, args.negative_seed) for mode in ("zero", "open", "disabled", "locked"))
    results = []
    for mode, seed in cases:
        result = trial(args.output, seed, mode)
        print(json.dumps(result), flush=True)
        results.append(result)
    (args.output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    if any(row["success"] != (row["mode"] == "reference") for row in results):
        raise SystemExit("Unexpected reference or negative result")


if __name__ == "__main__":
    main()
