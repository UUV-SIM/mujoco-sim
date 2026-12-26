"""Unpaced, synchronized complete contact runs. One batch size per process."""

import argparse
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import mujoco
import mujoco_warp
import newton
import numpy as np
import warp as wp

from .env import GPUValveEnv
from .physical_assembly import memory


def measure(device):
    wp.synchronize_device(device)
    m = memory(device)
    m.update(rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             pool_peak=wp.get_mempool_used_mem_high(device),
             pool_used=wp.get_mempool_used_mem_current(device), host_load=os.getloadavg())
    if m["host_available"] < 16 << 30 or m["gpu_free"] < .30*m["gpu_total"]:
        raise MemoryError(f"Headroom limit reached: {m}")
    return m


def episode(env, seeds, folder, label):
    device = env.device
    start = perf_counter()
    env.reset(seeds)
    before = measure(device)
    events = [wp.Event(device, enable_timing=True) for _ in range(2)]
    stream = wp.get_stream(device)
    elapsed = []
    both = []
    begin = perf_counter()
    for step in range(env.horizon):
        t = perf_counter()
        stream.record_event(events[0])
        env.step(env.reference_actions())
        stream.record_event(events[1])
        wp.synchronize_stream(stream)
        elapsed.append(perf_counter()-t)
        both.append(wp.get_event_elapsed_time(*events, synchronize=False))
        if step == 24:
            during = measure(device)
        if step >= 43 and not env.active.numpy().any():
            break
    wp.synchronize_device(device)
    end = perf_counter()
    after = measure(device)
    rows = env.metrics()
    wall = end-begin
    ticks = sum(r["physics_steps"] for r in rows)
    actions = sum((r["physics_steps"]+99)//100 for r in rows)
    n = len(rows)
    summary = dict(
        worlds=n, label=label, wall_s=wall, device_stream_ms=sum(both), reset_s=begin-start,
        active_ticks=ticks, active_transitions=actions, batch_steps=len(elapsed),
        solver_ticks=n*100*len(elapsed), transitions_s=actions/wall, active_ticks_s=ticks/wall,
        p50_p95_p99_p999_max_ms=np.percentile(np.array(elapsed)*1000, [50, 95, 99, 99.9, 100]).tolist(),
        successes=sum(r["success"] for r in rows), unsafe=sum(r["unsafe"] for r in rows),
        contacted=sum(r["bilateral_s"] > 0 for r in rows), max_load=max(r["peak_force_n"] for r in rows),
        free_gpu_min=min(m["gpu_free"] for m in (before, during, after)),
        host_min=min(m["host_available"] for m in (before, during, after)),
        peak_rss_kib=after["rss_peak_kib"], pool_peak=after["pool_peak"])
    detail = dict(summary=summary, before=before, contact=during, after=after, results=rows,
                  host_batch_steps_s=elapsed, device_stream_ms=both)
    (folder / f"{label}.json").write_text(json.dumps(detail, allow_nan=False) + "\n")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("worlds", type=int)
    parser.add_argument("--unique", action="store_true", help="Use seeds starting at 2000")
    args = parser.parse_args()
    args.output.mkdir()
    dev = wp.get_device("cuda:0")
    start = perf_counter()
    pre = measure(dev)
    print("Preflight", pre, flush=True)
    env = GPUValveEnv(args.worlds, device=dev)
    try:
        ready = measure(dev)
        seeds = [2000+i if args.unique else 701+i%3 for i in range(args.worlds)]
        versions = {p.__name__: p.__version__ for p in (mujoco, mujoco_warp, wp, newton, np)}
        setup = dict(device=dev.name, versions=versions, preflight=pre, ready=ready,
                     setup_s=perf_counter()-start, worlds=env.plant.data.nworld, seeds=seeds,
                     naconmax=env.plant.data.naconmax, njmax=env.plant.data.njmax)
        (args.output / "setup.json").write_text(json.dumps(setup, allow_nan=False) + "\n")
        for label in ("cold", "warm"):
            episode(env, seeds, args.output, label)
    finally:
        env.close()


if __name__ == "__main__":
    main()
