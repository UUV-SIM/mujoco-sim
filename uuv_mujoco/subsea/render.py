"""Offline optical playback. No step functions, middleware or vehicle imports."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from .optics import camera_intrinsics, underwater
from .pool_faces import pool_from_model
from .pool_finish import finish_frame
from .record import Replay


@contextmanager
def _video(output, width, height, fps):
    binary = shutil.which("ffmpeg")
    if not binary:
        raise RuntimeError("An ffmpeg executable with libx264 is required for MP4 export")
    args = [binary, "-nostdin", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(fps),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast",
            "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        if encoder.stdin is None:
            raise RuntimeError("Missing video encoder input")
        try:
            yield encoder.stdin
        finally:
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("Video encoding failed")


def _times(replay, args):
    if (not 64 <= args.width <= 1920 or not 64 <= args.height <= 1080
            or args.width % 2 or args.height % 2 or not 1 <= args.fps <= 60):
        raise ValueError("Select even dimensions from 64x64 through 1920x1080 and 1-60 fps")
    begin, end = args.time, args.time + args.seconds
    if (not math.isfinite(begin+end) or args.seconds < 0
            or begin < replay.times[0] or end > replay.times[-1]+1e-8):
        raise ValueError(f"Playback must lie within {replay.times[0]:g}-{replay.times[-1]:g} s")
    n = max(1, math.ceil(args.fps*args.seconds-1e-9))
    return np.minimum(replay.times[-1], begin + np.arange(n)/args.fps)


def _usd(replay, args, times):
    from pxr import Usd, UsdUtils

    from .stage import Stage

    output = args.out.resolve()
    doc = Usd.Stage.CreateNew(str(output / "scene.usdc"))
    doc.SetTimeCodesPerSecond(args.fps)
    doc.SetFramesPerSecond(args.fps)
    doc.SetStartTimeCode(0.)
    doc.SetEndTimeCode(len(times)-1.)
    scene = Stage(doc, replay.model, replay.seek(times[0]), output / "materials",
                  seed=replay.scene.config.seed, lamps=not args.no_lamps, water=args.water)
    doc.SetDefaultPrim(doc.GetPrimAtPath(scene.root))
    for i, t in enumerate(times):
        data = replay.seek(t)
        scene.update(data, i)
        scene.camera(data, args.camera, args.width, args.height, i)
    layer = doc.GetRootLayer()
    UsdUtils.ModifyAssetPaths(layer, lambda path: str(Path(path).relative_to(output)))
    layer.Save()
    return "scene.usdc"


def wet_frame(rgb, depth, model, data, camera, config, water, *, lamps=True, rtx=False):
    """Use the same optical pose and simulation time as the source pass."""
    i = model.camera(camera).id
    pool = pool_from_model(model)
    if pool and not rtx:
        rgb = finish_frame(rgb, depth, pool, data.cam_xpos[i], data.cam_xmat[i],
                           float(model.cam_fovy[i]), surface=False)
    poses = []
    if lamps and not rtx:
        basis = data.cam_xmat[i].reshape(3, 3) * (1., -1., -1.)
        for name in ("lamp_left", "lamp_right"):
            try:
                light = data.site(name)
            except KeyError:
                # The research camera does not declare the composed lamp sites.
                continue
            offset = (light.xpos - data.cam_xpos[i]) @ basis
            axis = light.xmat.reshape(3, 3)[:, 0] @ basis
            poses.append((offset, axis))
    return underwater(rgb, depth, float(model.cam_fovy[i]), water, seed=config.seed,
                      time_s=float(data.time), lamps=lamps, lamp_poses=poses,
                      lit_input=rtx, particles=True, vignette=.14, current=config.current,
                      position=data.cam_xpos[i], rotation=data.cam_xmat[i],
                      far_m=model.vis.map.zfar*model.stat.extent, pool=pool)


def _frame_sequence(replay, args, times, report):
    from PIL import Image

    from .camera import Camera

    m = replay.model
    name = args.camera
    movie = args.seconds > 0
    rtx = args.renderer == "rtx"
    output = "video.mp4" if movie else "color.png"
    index = m.camera(name).id
    tick = perf_counter()
    engine = encoder = None
    with ExitStack() as resources:
        if rtx:
            from .rtx import RTX

            engine = resources.enter_context(RTX(m, replay.seek(times[0]), name, args.width,
                                             args.height, seed=replay.scene.config.seed,
                                             samples=args.samples, water=args.water,
                                             lamps=not args.no_lamps))
            report.update(versions={key: version(key) for key in
                                    ("newton", "ovrtx", "ovstage", "usd-core", "warp-lang")},
                          passes_per_frame=args.samples)
        else:
            # Use MSAA only on the private playback model for native RGB.
            # The live station and the depth-only RTX pass stay lightweight.
            m.vis.quality.offsamples = 4
            report["msaa_samples"] = 4
            report["directional_shadows"] = False
        sensor = resources.enter_context(Camera(m, args.width, args.height))
        if movie:
            encoder = resources.enter_context(_video(args.out / output, args.width, args.height,
                                                      args.fps))
        poses = []
        for i, timestamp in enumerate(times):
            data = replay.seek(timestamp)
            if engine is not None:
                rgb = engine.capture(data)
                depth = sensor.depth(data, name)
            else:
                rgb, depth = sensor.capture(data, name)
            wet = wet_frame(rgb, depth, m, data, name, replay.scene.config, args.water,
                            lamps=not args.no_lamps, rtx=rtx)
            poses.append(np.r_[data.cam_xpos[index], data.cam_xmat[index]])
            if not i:
                report["first_frame_s"] = perf_counter() - tick
                Image.fromarray(rgb).save(args.out / "source.png")
                np.save(args.out / "axial_depth_m.npy", depth, allow_pickle=False)
                Image.fromarray(wet).save(args.out / "color.png")
            if encoder is not None:
                encoder.write(wet.tobytes())
                if i and i % 48 == 0:
                    print(f"Rendered {i}/{len(times)} frames", flush=True)
        np.savez_compressed(args.out / "camera.npz", times=times, optical_frames=np.asarray(poses))
    return output


def render(args):
    replay = Replay(args.trace)
    times = _times(replay, args)
    K = camera_intrinsics(replay.model, args.camera, args.width, args.height)
    args.out.mkdir(parents=True, exist_ok=False)
    tick = perf_counter()
    report = {"scene_sha256": replay.scene.digest, "trace_sha256": replay.manifest["trace_sha256"],
                  "trace_duration_s": replay.duration, "start_s": float(times[0]), "end_sample_s": float(times[-1]),
                  "frames": len(times), "fps": args.fps, "renderer": args.renderer, "water": args.water,
                  "lamps": not args.no_lamps, "sensor": args.camera, "width": args.width, "height": args.height,
                  "intrinsic_matrix": K.tolist(), "mujoco": version("mujoco")}
    if args.renderer == "usd":
        artifact = _usd(replay, args, times)
    else:
        artifact = _frame_sequence(replay, args, times, report)
    report.update(file=artifact, wall_s=perf_counter()-tick)
    with (args.out / artifact).open("rb") as stream:
        report["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    (args.out / "render.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    return report
