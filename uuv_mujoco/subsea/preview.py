"""Non-blocking local RGB preview. A slow or missing renderer has no control authority."""
from __future__ import annotations

import multiprocessing as mp
import os
import signal
import sys
from dataclasses import asdict
from queue import Empty, Full
from time import monotonic


def _decode_frame(cv2, capture, clip, index):
    # A seek rewinds inter-frame codecs to a keyframe. Step over small gaps
    # when playing and seek only for backwards or distant requests.
    cursor = round(capture.get(cv2.CAP_PROP_POS_FRAMES))
    if 0 <= index - cursor <= 12:
        for _ in range(index - cursor):
            if not capture.grab():
                raise RuntimeError("Cannot advance the RTX clip")
    elif not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
        raise RuntimeError("Cannot seek the RTX clip")
    ok, image = capture.read()
    if (not ok or image.shape[:2] != (clip.height, clip.width)
            or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1):
        raise RuntimeError("Cannot decode the requested RTX frame")
    return image


def _worker(inbox, outbox, done):
    if mp.parent_process() is not None:
        # The parent handles terminal interrupts and closes the camera through done.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    # All GL objects live and die on this process's main thread.
    if sys.platform == "linux":
        os.environ.setdefault("MUJOCO_GL", "egl")
    import cv2
    import mujoco as mj

    from .camera import Camera
    from .render import wet_frame
    from .scene import SceneConfig, build

    cv2.setNumThreads(1)
    scene = sensor = data = capture = current_clip = None
    parent = os.getppid()
    try:
        while not done.is_set() and os.getppid() == parent:
            try:
                token, seq, config, digest, timestamp, qpos, name, water, lamps, clip = inbox.get(timeout=.2)
            except Empty:
                continue
            try:
                if clip is not None:
                    if not clip.start <= timestamp <= clip.end + 1e-8:
                        raise ValueError("Time outside the RTX clip")
                    if clip != current_clip:
                        if capture:
                            capture.release()
                        capture = cv2.VideoCapture(clip.path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
                        if not capture.isOpened():
                            current_clip = None
                            raise RuntimeError("Cannot open the RTX clip")
                        current_clip = clip
                    index = clip.frame_index(timestamp)
                    image = _decode_frame(cv2, capture, clip, index)
                    timestamp = clip.start + index / clip.fps
                else:
                    if capture:
                        capture.release()
                        current_clip = capture = None
                    if scene is None or sensor is None or data is None or scene.digest != digest:
                        if sensor:
                            sensor.close()
                            sensor = None
                        profile = config.pop("physics_profile", None)
                        scene = build(SceneConfig(**config), profile=profile)
                        if scene.digest != digest:
                            raise RuntimeError("Camera scene hash mismatch")
                        data = mj.MjData(scene.model)
                        sensor = Camera(scene.model, 576, 324)
                    data.time = timestamp
                    data.qpos[:] = qpos
                    mj.mj_forward(scene.model, data)
                    image, depth = sensor.capture(data, name)
                    rgb = wet_frame(image, depth, scene.model, data, name, scene.config,
                                    water, lamps=lamps)
                    image = rgb[:, :, ::-1]
                ok, pixels = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise RuntimeError("Preview JPEG encoding failed")
                packet = (token, seq, timestamp, pixels.tobytes(), "")
            except Exception as exc:  # noqa: BLE001 - isolate renderer failures from pilot input
                packet = (token, seq, timestamp, None, str(exc)[:250])
            # Only this child may wait. The final paused frame must not be lost.
            while not done.is_set() and os.getppid() == parent:
                try:
                    outbox.put(packet, timeout=.1)
                    break
                except Full:
                    continue
    finally:
        # A closing consumer may have stopped reading a large buffered JPEG.
        if hasattr(outbox, "cancel_join_thread"):
            outbox.cancel_join_thread()
        if sensor:
            sensor.close()
        if capture:
            capture.release()


class Preview:
    """Single-slot input and output with generation checks on scene/time changes."""

    def __init__(self):
        ctx = mp.get_context("spawn")
        self.inbox = ctx.Queue(maxsize=1)
        self.outbox = ctx.Queue(maxsize=1)
        self.quit = ctx.Event()
        self.child = ctx.Process(target=_worker, args=(self.inbox, self.outbox, self.quit),
                                 name="subsea-rgb", daemon=True)
        self.child.start()
        self.error = ""
        self.generation = 0
        self.seq = self.rejected = self.received = self.lost = 0
        self.latest: tuple[int, float, bytes] | None = None
        self.last_submit = self.last_time = -1.
        self.last_received = -1
        self.last_poll = monotonic()

    def flush(self):
        self.latest = None
        self.generation += 1
        self.last_submit = self.last_time = -1.
        self.error = ""

    def poll(self):
        self.last_poll = monotonic()
        if not self.child.is_alive():
            self.error = f"Camera worker stopped ({self.child.exitcode})"
        try:
            generation, seq, when, pixels, error = self.outbox.get_nowait()
        except Empty:
            return
        self.lost += max(0, seq-self.last_received-1)
        self.last_received = seq
        if self.generation != generation:
            self.rejected += 1
            return
        self.received += 1
        self.error = error
        if not error:
            self.latest = (seq, when, pixels)

    def offer(self, scene, data, name, water, lamps, *, clip=None):
        now = monotonic()
        interval = 1. / min(clip.fps, 30) if clip else .12
        frame = clip.frame_index(data.time) if clip else data.time
        if self.error or now-self.last_submit < interval or self.last_time == frame:
            return
        self.last_submit = now
        sample = (self.generation, self.seq, dict(asdict(scene.config), physics_profile=scene.profile), scene.digest,
                  float(data.time), data.qpos.copy(), name, water, lamps, clip)
        try:
            self.inbox.put_nowait(sample)
        except Full:
            self.rejected += 1
            return
        self.seq += 1
        self.last_time = frame

    def close(self):
        self.quit.set()
        self.child.join(timeout=2.)
        if self.child.is_alive():
            self.child.terminate()
            self.child.join(timeout=1.)
        if self.child.is_alive():
            self.child.kill()
            self.child.join()
        for channel in (self.inbox, self.outbox):
            channel.cancel_join_thread()
            channel.close()
        self.child.close()
