"""Portable visual review of a chronological, approximately paired field pass."""
from __future__ import annotations

import base64
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image


def optical_frames(path):
    """Extract bounded, timestamped camera previews from the same ROS 1 bag."""
    from rosbags.rosbag1 import Reader
    frames = []
    with Reader(path) as reader:
        links = [c for c in reader.connections if c.topic == '/image/compressed_image/data']
        if not links:
            return frames
        if any(c.msgtype != 'sensor_msgs/msg/CompressedImage' or c.digest != '8f7a12909da2c9d3332d540a0977563f' for c in links):
            raise ValueError('Unexpected optical message definition')
        for _, _, payload in reader.messages(connections=links):
            if len(payload) < 24:
                continue
            _, sec, ns, n = struct.unpack_from('<4I', payload)
            if ns >= 1_000_000_000 or n > 4096 or 16+n+8 > len(payload):
                continue
            pos = 16+n
            fmtlen, = struct.unpack_from('<I', payload, pos)
            pos += 4
            if fmtlen > 128 or pos+fmtlen+4 > len(payload):
                continue
            fmt = payload[pos:pos+fmtlen].lower()
            pos += fmtlen
            size, = struct.unpack_from('<I', payload, pos)
            pos += 4
            raw = payload[pos:]
            if b'jpeg' not in fmt or size != len(raw) or not 4 <= size <= 10_000_000 or not raw.startswith(b'\xff\xd8'):
                continue
            try:
                with Image.open(io.BytesIO(raw)) as image:
                    if image.format != 'JPEG' or image.width*image.height > 20_000_000:
                        continue
                    image.thumbnail((480, 270))
                    dest = io.BytesIO()
                    image.convert('RGB').save(dest, 'JPEG', quality=65, optimize=True)
                frames.append((sec*1_000_000_000+ns, base64.b64encode(dest.getvalue()).decode('ascii')))
            except (OSError, ValueError):
                continue
    return sorted(frames)


def write_timeline(path, rows, floor_db, optical):
    from .field import _heatmap_png
    times = np.asarray([t for t, _ in optical], dtype=np.int64)
    payload = []
    offsets = []
    for stamp, seq, distance, a, b in rows:
        if a.shape != b.shape:
            raise ValueError("Mismatched ECHO arrays")
        b = np.where(b >= 10**(floor_db/10), b, 0.)
        ai, _ = _heatmap_png(a)
        bi, _ = _heatmap_png(b)
        camera, delta = None, None
        if len(times):
            j = int(np.searchsorted(times, stamp))
            candidates = [x for x in (j-1, j) if 0 <= x < len(times)]
            k = min(candidates, key=lambda x: abs(int(times[x])-stamp))
            delta = int(times[k])-stamp
            if abs(delta) <= 70_000_000:
                camera = optical[k][1]
                offsets.append(abs(delta)*1e-6)
            else:
                delta = None
        payload.append([int(stamp), int(seq), round(float(distance), 4), ai, bi, camera, delta])
    template = Path(__file__).with_name("web") / "field.html"
    html = template.read_text(encoding="utf-8").replace("@FLOOR@", json.dumps(float(floor_db)))
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    path.write_text(html.replace("@FRAMES@", data), encoding="utf-8")
    return {"frames": len(payload), "optical_matches": len(offsets), "tolerance_ms": 70,
            "max_abs_offset_ms": max(offsets, default=None)}
