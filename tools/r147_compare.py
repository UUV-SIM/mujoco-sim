"""Pair production CPU and CUDA releases on identical controls and time windows.

The measured velocities are missing in a subset of the 10 Hz records. Keep
their joint mask and equal release weights. The optional Stonefish column uses
the original nominal thrust study only, never the lower-rate PWM replay.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from tools.r147_replay import DT, MANIFEST, PRODUCT, PROFILES, TERMS, observations, sha
from tools.r147_scores import STARTS, METRICS, _group, _series, errors, pool, signals


def in_tank_samples(tick):
    """Count positive 10 Hz sample instants strictly before a boundary crossing."""
    if tick is None:
        return 300
    if type(tick) is not int or not 1 <= tick <= 60000:
        raise ValueError("Bad crossing tick")
    return (tick - 1) // 200


def check_pair(reference, row):
    keys = ("key", "mode", "command_hz", "voltage", "command_sha256", "release_sha256")
    if (any(reference[k] != row[k] for k in keys)
            or any(reference["sources"].get(k) != row["sources"].get(k)
                   for k in ("scene", "archive", "export", "launch"))):
        raise ValueError("Unequal release, commands, scene, voltage or source")


def load(root, mode, profile, device, key):
    path = root / f"{mode}-{profile}-{device}-{key}"
    row = json.loads((path / "metrics.json").read_text())
    trace = path / "trajectory.npz"
    hz = 80 if mode == "nominal" else 100
    expected = dict(key=key, mode=mode, profile=profile, device=device, samples=300, ticks=60000, dt=DT,
                    contacts=0, actual="cpu" if device == "cpu" else "cuda:0", cpu_solver=False,
                    command_hz=hz, trajectory_sha256=sha(trace))
    if profile in PROFILES:
        expected.update(model_sha256=MANIFEST, term_names=list(TERMS))
    if any(row.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Invalid replay identity at {path}")
    shapes = dict(raw=(301, 13), signals=(301, 6), applied=(30 * hz, 6))
    if profile in PROFILES:
        shapes["terms"] = (300, len(TERMS), 6)
    with np.load(trace, allow_pickle=False) as data:
        arrays = {name: data[name] for name in shapes}
    if any(a.shape != shapes[k] or not np.isfinite(a).all() for k, a in arrays.items()):
        raise ValueError(f"Invalid trajectory at {path}")
    if not np.all(np.max(abs(arrays["applied"]), axis=0) > .01):
        raise ValueError(f"Missing motor response at {path}")
    np.testing.assert_allclose(observations(arrays["raw"]), arrays["signals"], rtol=0., atol=1.e-9)
    return row, arrays


def compare(study, root, mode, profiles):
    folder = study / "balance410" / "short01"
    series, archived = _series(folder/"series.csv"), _group(folder/"scores.csv")
    totals = defaultdict(lambda: defaultdict(list))
    proof, peaks = {}, defaultdict(dict)

    def peak(lane, field, delta):
        value = float(np.max(np.abs(delta)))
        peaks[lane][field] = max(value, peaks[lane].get(field, 0.))

    for key in STARTS:
        rows = series[key]
        if len(rows) != 301 or not np.allclose([float(r["t"]) for r in rows], np.arange(301)/10):
            raise ValueError("Unexpected release clock")
        real = signals(rows[1:], "real")
        lanes, prefix, traces = {}, {}, {}
        if mode == "nominal":
            stamp = archived[key]["sf"]["first_exit_s"]
            prefix["sf"] = in_tank_samples(round(float(stamp)/DT) if stamp else None)
            lanes["sf"] = signals(rows[1:], "sf")
        ref = None
        for profile in profiles:
            for device in ("cpu", "cuda"):
                row, data = load(root, mode, profile, device, key)
                if ref is None:
                    ref, initial = row, data["raw"][0]
                check_pair(ref, row)
                np.testing.assert_array_equal(data["raw"][0], initial)
                lane = f"{profile}/{device}"
                traces[lane] = row["trajectory_sha256"]
                prefix[lane] = in_tank_samples(row["crossing_tick"])
                lanes[lane] = data["signals"][1:]
                np.testing.assert_allclose(errors(real, lanes[lane]), row["rmse"], rtol=1.e-9)
                if device == "cpu":
                    cpu = data
                    continue
                for name in ("raw", "applied"):
                    peak(profile, name, data[name] - cpu[name])
                for i, name in enumerate(METRICS):
                    peak(profile, name, data["signals"][:, i] - cpu["signals"][:, i])
                if "terms" in data:
                    for i, name in enumerate(TERMS):
                        delta = data["terms"][:, i] - cpu["terms"][:, i]
                        peak(profile, "first_" + name, delta[0])
                        peak(profile, name, delta)
        n = min(prefix.values())
        if not n:
            raise ValueError(f"No shared in-tank observations for {key}")
        proof[key] = dict(common_n=n, velocity_n=int(np.isfinite(real[:, 0]).sum()), in_tank=prefix,
                          voltage=ref["voltage"], release=ref["release_sha256"],
                          commands=ref["command_sha256"], trajectories=traces)
        for lane, simulated in lanes.items():
            out = totals[lane]
            out["inside"].append(prefix[lane] == 300)
            out["five"].append(errors(real[:50], simulated[:50]))
            out["common"].append(errors(real[:n], simulated[:n]))
            out["full"].append(errors(real, simulated))
            if key != "r220":
                out["without_r220"].append(out["full"][-1])
    report = {}
    for lane, stats in totals.items():
        report[lane] = {"inside": sum(stats.pop("inside"))}
        report[lane].update({name: dict(zip(METRICS, pool(scores), strict=True)) for name, scores in stats.items()})
    return dict(mode=mode, starts=len(proof), shared_samples=sum(v["common_n"] for v in proof.values()),
                reference_sha256=sha(folder/"series.csv"), summary=report, cpu_cuda_abs_peak=peaks, evidence=proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=("nominal", "pwm"), required=True)
    parser.add_argument("--profiles", choices=PROFILES+PRODUCT, nargs="+", default=PROFILES+PRODUCT)
    args = parser.parse_args()
    report = compare(args.study, args.root, args.mode, args.profiles)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
