"""Read completed R147 comparisons without importing or running study code."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

METRICS = ("surge_m_s", "sway_m_s", "relative_depth_cm", "roll_deg", "pitch_deg", "accumulated_yaw_deg")
STARTS = ("r0", "r40", "r70", "r100", "r130", "r160", "r190", "r220", "r250", "r280", "r310", "r340")
TABLES = ("short01", "long01", "closed01", "buoyshort01", "buoylong01", "split01", "buoysplit01")


def errors(real, simulated):
    """Score 10 Hz samples after release. Preserve complete turns in yaw."""
    if real.shape != simulated.shape or real.ndim != 2 or real.shape[1] != 6 or not len(real):
        raise ValueError("Expected paired six-axis observations")
    if (not np.isfinite(simulated).all() or not np.isfinite(real[:, 2:]).all()
            or np.isinf(real[:, :2]).any() or not np.array_equal(np.isnan(real[:, 0]), np.isnan(real[:, 1]))):
        raise ValueError("Invalid motion sample or velocity mask")
    delta = simulated - real
    delta[:, 3:5] = (delta[:, 3:5] + 180.) % 360. - 180.
    if not np.any(np.isfinite(delta[:, 0])):
        raise ValueError("No paired velocities in the selected window")
    return np.sqrt(np.nanmean(delta ** 2, axis=0))


def pool(rmse):
    """Weight starts equally, regardless of the duration of their valid data."""
    if not len(rmse) or not np.isfinite(rmse).all():
        raise ValueError("Expected finite per-start RMSE")
    return np.sqrt(np.mean(np.square(rmse), axis=0))


def _records(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def _column(row):
    return (row["setting"] + "_" if "setting" in row else "") + row["lane"]


def _summary(rows):
    return dict(zip(METRICS, pool(rows), strict=True))


def _group(table):
    rows = defaultdict(dict)
    for row in _records(table):
        key, lane = row["key"], _column(row)
        if lane in rows[key]:
            raise ValueError(f"Duplicate score for {key} and {lane}")
        rows[key][lane] = row
    return rows


def _series(table):
    groups = defaultdict(list)
    for row in _records(table):
        groups[row["key"]].append(row)
    return groups


def signals(rows, lane):
    return np.asarray([[float(row[f"{lane}_{field}"] or "nan") for field in METRICS] for row in rows])


def audit(folder):
    """Recompute the published comparisons and common in-tank windows."""
    files = [folder / "scores.csv"]
    scores = _group(files[0])
    split = "split" in folder.name
    if split:
        scores = {k: v for k, v in scores.items() if all(r["split"] == "withheld" for r in v.values())}
        if len(scores) != 11:
            raise ValueError("Expected the 11 separate withheld windows")
    else:
        keys = ("sl0000",) if "long" in folder.name else STARTS
        files.append(folder / "series.csv")
        series = _series(files[1])
        if scores.keys() != set(keys) or series.keys() != scores.keys():
            raise ValueError("Missing or unexpected release")
    lanes = ({"previous_" + s for s in ("cpu", "gpu", "sf")} | {"neutral_" + s for s in ("cpu", "gpu", "sf")}
             if folder.name.startswith("buoy") else {"cpu", "gpu", "old_cpu", "old_gpu", "sf"})
    if any(row.keys() != lanes for row in scores.values()):
        raise ValueError("Missing or unexpected solver")
    result = dict(starts=len(scores), paired_in_tank=0, source_sha256={
        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    totals = {lane: defaultdict(list) for lane in sorted(lanes)}
    for key, entries in scores.items():
        common = int(next(iter(entries.values()))["common_n"])
        if not all(int(row["common_n"]) == common for row in entries.values()):
            raise ValueError("Mismatched in-tank intervals")
        result["paired_in_tank"] += common
        if not split:
            rows = series[key]
            n = 3834 if key == "sl0000" else 300
            times = np.asarray([float(r["t"]) for r in rows])
            if len(times) != n+1 or not np.allclose(times, np.arange(n+1) / 10, atol=1.e-8, rtol=0.):
                raise ValueError("Unexpected sample clock")
            if [int(r["common"]) for r in rows] != [int(i <= common) for i in range(n+1)]:
                raise ValueError("Unexpected in-tank mask")
            real = signals(rows[1:], "real")
        for lane, record in entries.items():
            out = totals[lane]
            published = [float(record[k]) for k in METRICS]
            out["full"].append(published)
            out["xy"].append(float(record["xy_m"]))
            out["inside"].append(not record.get("first_exit_s", record.get("exit_index")))
            if split:
                continue
            values = signals(rows[1:], lane)
            np.testing.assert_allclose(errors(real, values), published, atol=1.e-7, rtol=1.e-8)
            out["five"].append(errors(real[:50], values[:50]))
            out["common"].append(errors(real[:common], values[:common]))
            if len(scores) > 1 and key != "r220":
                out["without_r220"].append(published)
    for lane, stats in totals.items():
        result[lane] = {"inside": sum(stats.pop("inside")), "xy_m": float(pool(stats.pop("xy")))}
        result[lane].update({key: _summary(values) for key, values in stats.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Completed balance410 results")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = {name: audit(args.archive / name) for name in TABLES}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
