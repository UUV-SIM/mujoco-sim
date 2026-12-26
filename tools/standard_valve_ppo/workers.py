"""Synchronous spawned worlds with explicit reset and bounded failure handling."""

import multiprocessing as mp
import os
import time
import traceback
from multiprocessing.connection import wait

import numpy as np


def valve():
    from uuv_mujoco.subsea.standard_valve import ValveEnv

    return ValveEnv()


def serve(pipe, factory):
    try:
        env = factory()
        try:
            pipe.send((True, (os.getpid(), env.action_dim, env.action_dt)))
            ready = False
            while True:
                op, arg = pipe.recv()
                if op == "close":
                    break
                if op == "reset":
                    result = env.reset(int(arg))
                    ready = True
                elif op == "snapshot":
                    p = env.plant
                    result = (p.tick, p.data.qpos.copy(), p.data.qvel.copy(), p.position.copy(),
                              p.data.site("tool_tip").xpos.copy())
                elif op == "idle":
                    result = None
                elif op == "step" and ready:
                    a = env.reference_action() if arg is None else arg
                    a = np.asarray(a, dtype=float)
                    if a.shape != (env.action_dim,) or not np.all(np.abs(a) <= 1):
                        raise ValueError("invalid action")
                    obs, r, term, trunc, info = env.step(a)
                    ready = not (term or trunc)
                    result = (obs, float(r), bool(term), bool(trunc), info, a)
                else:
                    raise ValueError(f"invalid operation {op}, reset required")
                pipe.send((True, result))
        finally:
            env.close()
        pipe.send((True, None))
    except BaseException:
        try:
            pipe.send((False, traceback.format_exc()))
        except OSError:
            pass
    finally:
        pipe.close()


class Worlds:
    def __init__(self, count, factory=valve, timeout=300):
        if count < 1:
            raise ValueError("need workers")
        self.count = count
        self.timeout = timeout
        self.factory = factory
        self.resets = 0
        self.pipes = []
        self.children = []

    def __enter__(self):
        ctx = mp.get_context("spawn")
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[key] = "1"
        try:
            for _ in range(self.count):
                local, remote = ctx.Pipe()
                child = ctx.Process(target=serve, args=(remote, self.factory))
                try:
                    child.start()
                except BaseException:
                    local.close()
                    raise
                finally:
                    remote.close()
                self.children.append(child)
                self.pipes.append(local)
            self.meta = self.receive()
            _, self.actions, self.dt = self.meta[0]
            if any(m[1:] != self.meta[0][1:] for m in self.meta):
                raise ValueError("worker metadata mismatch")
            return self
        except BaseException:
            self.shutdown()
            raise

    def receive(self):
        pending = dict(zip(self.pipes, range(self.count)))
        result = [None] * self.count
        deadline = time.monotonic() + self.timeout
        while pending:
            ready = wait(pending, timeout=max(0, deadline - time.monotonic()))
            if not ready:
                raise TimeoutError(f"workers stalled {list(pending.values())}")
            for pipe in ready:
                i = pending.pop(pipe)
                try:
                    ok, reply = pipe.recv()
                except EOFError as exc:
                    raise RuntimeError(f"worker {i} exited early") from exc
                if not ok:
                    raise RuntimeError(f"worker {i} failed\n{reply}")
                result[i] = reply
        return result

    def reset(self, seeds):
        """Bound the lifetime of native scene resources at a synchronized reset."""
        if self.resets == 10:
            self.__exit__(None, None, None)
            self.pipes.clear()
            self.children.clear()
            self.resets = 0
            self.__enter__()
        self.resets += 1
        return self.call([("reset", s) for s in seeds] + [("idle", None)] * (self.count - len(seeds)))

    def call(self, requests):
        for pipe, request in zip(self.pipes, requests, strict=True):
            pipe.send(request)
        return self.receive()

    def shutdown(self):
        for pipe in self.pipes:
            pipe.close()
        for child in self.children:
            if child.is_alive():
                child.terminate()
            child.join(2)
            if child.is_alive():
                child.kill()
                child.join()
            child.close()
        self.children.clear()
        self.pipes.clear()

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.call([("close", None)] * self.count)
                for child in self.children:
                    child.join(5)
                    if child.exitcode != 0:
                        raise RuntimeError(f"worker exit {child.exitcode}")
        finally:
            self.shutdown()
