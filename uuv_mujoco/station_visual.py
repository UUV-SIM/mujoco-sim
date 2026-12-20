"""Live, read-only display products of a single physical run."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import math
import time

import numpy as np

from .station_viewer import apply_frame

_MOUNTED = ("subsea_cam", "stereo_left", "stereo_right", "jaw_cam", "tool_cam")
_KINDS = ("rgb", "wet", "depth")
_DEPTH_MAX_M = 15
_MAX_AGE_S = .5


def sensor_reports(pilot, sim_ns):
    """Keep measurement age on the simulation clock and transport loss separate."""
    reports = {}
    if type(sim_ns) is not int:
        return reports
    now = sim_ns * 1.e-9
    for name in ("imu", "bar30", "dvl", "tool", "ping360", "echo"):
        if name not in pilot.latest or not pilot.fresh(name):
            continue
        packet = pilot.latest[name]
        capture = packet.get("capture_s")
        arrival = packet.get("arrival_s", capture if name == "tool" else None)
        if not (type(capture) in (int, float) and 0 <= capture <= now + 1.e-8):
            continue
        row = dict(age_ms=max(0., (now - capture)*1000),
                   lost=pilot.lost.get(name, 0) + packet.get("lost", 0))
        if arrival is not None:
            if not (type(arrival) in (int, float) and capture <= arrival <= now + 1.e-8):
                continue
            row["delay_ms"] = (arrival - capture)*1000
        valid = packet.get("valid")
        if name == "imu":
            valid = all(len(packet.get(key, [])) == 3 and all(map(math.isfinite, packet[key]))
                        for key in ("gyro_rad_s", "accel_m_s2"))
        elif name == "bar30":
            valid = math.isfinite(packet.get("pressure_pa", math.nan))
        elif name == "ping360":
            valid = bool(packet.get("profile"))
        if type(valid) is bool:
            row["valid"] = valid
        reports[name] = row
    return reports


def _jpeg(array):
    from PIL import Image

    stream = BytesIO()
    Image.fromarray(array).save(stream, "JPEG", quality=91)
    return stream.getvalue()


class VisualFeed:
    """Render only requested, recent poses. All GL work stays on one thread."""

    def __init__(self, run, model):
        self.run, self.model = run, model
        names = {model.camera(i).name for i in range(model.ncam)}
        self.camera_ids = ["inspection_forward", *(name for name in _MOUNTED if name in names)]
        self.snapshots = {}
        self.publication = 0
        self.jobs = {}
        self.warmup = None
        self.view = self.clip = self.video = None
        self.water = "coastal"
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="station-camera")

    def publish(self, seq, frame, stamp):
        now = time.monotonic()
        for old, (created, _, _, _) in list(self.snapshots.items()):
            if now - created >= _MAX_AGE_S or seq - old >= 12:
                del self.snapshots[old]
        self.jobs = {key: job for key, job in self.jobs.items() if key[0] in self.snapshots or not job.done()}
        if (self.executor is None or not 0 <= now - stamp < _MAX_AGE_S or frame is None
                or len(frame) != 2 + self.model.nq + self.model.nu or not np.isfinite(frame).all()):
            return []
        paths = {}
        result = []
        for camera in self.camera_ids:
            for kind in (("rgb",) if camera == "recorded_rtx" else _KINDS):
                src = f"/camera.jpg?run={self.run}&seq={seq}&camera={camera}&kind={kind}"
                paths[src] = (camera, kind)
                row = dict(run=self.run, seq=seq, camera=camera, kind=kind, src=src,
                           capture_s=float(frame[0]))
                if kind == "depth":
                    raw = f"/camera.npz?run={self.run}&seq={seq}&camera={camera}"
                    paths[raw] = (camera, "raw")
                    row.update(depth_min_m=0, depth_max_m=_DEPTH_MAX_M, raw_src=raw)
                result.append(row)
        self.publication += 1
        self.snapshots[seq] = stamp, frame.copy(), paths, self.publication
        return result

    def prewarm(self, seq):
        """Compile the camera pipeline once on its own GL thread while disarmed."""
        if self.warmup is None and seq in self.snapshots:
            _, frame, _, _ = self.snapshots[seq]
            self.warmup = self.executor.submit(self._prime, frame)

    def _prime(self, frame):
        try:
            self.capture(frame, self.camera_ids[0])
        except Exception as exc:
            print(f"[station] Camera warmup unavailable: {exc!r}", flush=True)

    def capture(self, frame, camera, *, water=None, lamps=True):
        """Derive aligned products from a single kinematic state without advancing it."""
        if camera == "recorded_rtx":
            import cv2
            from .subsea.preview import _decode_frame
            if self.video is None:
                self.video = cv2.VideoCapture(self.clip.path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
            frame = _decode_frame(cv2, self.video, self.clip, self.clip.frame_index(frame[0]))
            return {"rgb": _jpeg(frame[:, :, ::-1])}
        if self.view is None:
            import mujoco
            from .subsea.viewer_optics import OpticalView

            self.data = mujoco.MjData(self.model)
            self.view = OpticalView(self.model, 480, 270)
        if not apply_frame(self.model, self.data, frame):
            raise ValueError("Camera pose does not match the active vehicle")
        products = self.view.capture(self.data, camera, water=self.water if water is None else water, lamps=lamps)
        depth = products["depth_m"]
        if not np.isfinite(depth).all():
            raise ValueError("Nonfinite camera depth")
        grey = np.rint(255*np.clip(depth/_DEPTH_MAX_M, 0., 1.)).astype(np.uint8)
        return dict(rgb=_jpeg(products["rgb"]), wet=_jpeg(products["wet"]), depth=_jpeg(grey), raw=products)

    async def get(self, path):
        # Strip only the two optional display parameters. The entire published
        # URL (including run, sequence, camera and kind) must still match.
        options = {}
        while True:
            base, _, token = path.rpartition("&")
            name, _, value = token.partition("=")
            if name not in ("water", "lamps"):
                break
            if name in options:
                return None
            options[name] = value
            path = base
        water = options.get("water", self.water)
        lamps = options.get("lamps", "1")
        if water not in ("coastal", "clear", "dark") or lamps not in ("0", "1"):
            return None
        for seq, snapshot in self.snapshots.items():
            stamp, frame, paths, publication = snapshot
            if path in paths:
                break
        else:
            return None
        if self.executor is None or time.monotonic() - stamp >= _MAX_AGE_S:
            return None
        camera, kind = paths[path]
        if options and camera == "recorded_rtx":
            return None
        key = seq, camera, water, lamps, publication
        if key not in self.jobs:
            # Do not let a slow client accumulate render work ahead of the pilot.
            busy = sum(not job.done() for job in self.jobs.values())
            if self.warmup is not None and not self.warmup.done():
                busy += 1
            if busy >= 2:
                return None
            # Each completed job holds raw RGB, wet RGB and depth for a pose.
            # Bound memory across all requested settings and observers.
            if len(self.jobs) >= 12:
                finished = next(k for k, job in self.jobs.items() if job.done())
                del self.jobs[finished]
            self.jobs[key] = self.executor.submit(self.capture, frame, camera, water=water, lamps=lamps == "1")
        try:
            result = await asyncio.shield(asyncio.wrap_future(self.jobs[key]))
        except Exception as exc:
            print(f"[station] Camera unavailable: {exc!r}", flush=True)
            return None
        if self.snapshots.get(seq) is not snapshot or time.monotonic() - stamp >= _MAX_AGE_S:
            return None
        if kind == "raw":
            # Reuse the exact RGB, axial depth and pose of the preview, without a second render.
            out = BytesIO()
            data = result["raw"]
            np.savez(out, run=self.run, seq=seq, spec=json.dumps(data["spec"], allow_nan=False),
                     rgb=data["rgb"], depth_m=data["depth_m"], wet=data["wet"])
            return out.getvalue()
        return result[kind]

    def clear(self):
        self.snapshots.clear()
        for job in self.jobs.values():
            job.cancel()
        self.jobs = {key: job for key, job in self.jobs.items() if not job.done()}

    def _release(self):
        if self.video is not None:
            self.video.release()
            self.video = None
        if self.view is not None:
            self.view.renderer.close()
            self.view = None

    def close(self):
        self.clear()
        executor, self.executor = self.executor, None
        if executor is not None:
            try:
                executor.submit(self._release).result()
            finally:
                executor.shutdown()
