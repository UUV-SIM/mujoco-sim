"""Validate offline RTX clips against their recorded simulation."""
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Clip:
    key: str
    path: str
    sensor: str
    water: str
    lamps: bool
    start: float
    end: float
    fps: int
    frames: int
    width: int
    height: int

    def frame_index(self, timestamp: float) -> int:
        return min(self.frames - 1, max(0, int((timestamp - self.start) * self.fps + 1e-8)))


def load_clip(root: Path, key: str, replay) -> Clip:
    sensors = {'chase': 'chase', 'valve': 'valve_cam'}
    if key not in sensors:
        raise ValueError('Unknown clip')
    folder = Path(root) / key
    metadata, video = folder / 'render.json', folder / 'video.mp4'
    if folder.is_symlink() or metadata.is_symlink() or video.is_symlink():
        raise ValueError('Clip files must not be symlinks')
    try:
        m = json.loads(metadata.read_text())
        with video.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        start, end, fps, frames = m['start_s'], m['end_sample_s'], m['fps'], m['frames']
        width, height = m['width'], m['height']
        if (m['renderer'] != 'rtx' or m['file'] != 'video.mp4' or m['sha256'] != digest
                or m['scene_sha256'] != replay.scene.digest
                or m['trace_sha256'] != replay.manifest['trace_sha256']
                or m['sensor'] != sensors[key] or m['water'] not in ('clear', 'coastal', 'dark')
                or type(m['lamps']) is not bool or type(fps) is not int or not 1 <= fps <= 60
                or type(frames) is not int or not 1 <= frames <= 1000000
                or type(width) is not int or type(height) is not int
                or not 64 <= width <= 1920 or not 64 <= height <= 1080
                or not all(type(x) in (int, float) and math.isfinite(x) for x in (start, end))
                or start < replay.times[0] or end > replay.times[-1] + 1e-8
                or not math.isclose(end, start + (frames-1)/fps, abs_tol=1e-7)):
            raise ValueError('Clip metadata does not match the recording')
        return Clip(key, str(video.resolve()), m['sensor'], m['water'], m['lamps'],
                    float(start), float(end), fps, frames, width, height)
    except (OSError, KeyError, TypeError, OverflowError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError('Invalid clip bundle') from exc
