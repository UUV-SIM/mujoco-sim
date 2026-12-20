"""Read a SOLAQUA ROS 1 recording without a ROS installation or live subscriptions.

The public ECHO bags are processed images. This reader preserves their numerical
values. Shape does not establish range, port/starboard orientation or calibration.
"""
from __future__ import annotations

import itertools
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TOPIC = "/sensor/sonoptix_echo/image"
TYPE = "sensors/msg/SonoptixECHO"
TYPE_HASH = "348b26b20671b98da836e61efdcf9685"


@dataclass(frozen=True)
class Observation:
    sequence: int
    stamp_ns: int
    receipt_ns: int
    frame_id: str
    layout_repeats: int
    image: np.ndarray


def decode_record(payload, receipt_ns=0):
    """Validate the custom serialized message including repeated height/width pairs."""
    raw = memoryview(payload)
    if len(raw) < 28:
        raise ValueError("Truncated ECHO header")
    sequence, seconds, ns, frame_size = struct.unpack_from("<4I", raw)
    if ns >= 1_000_000_000 or frame_size > 4096 or frame_size + 20 > len(raw):
        raise ValueError("Invalid frame ID or time")
    p = 16 + frame_size
    frame_id = bytes(raw[16:p]).decode("utf-8")
    (ndim,) = struct.unpack_from("<I", raw, p)
    p += 4
    if ndim == 0 or ndim % 2 or ndim > 131072:
        raise ValueError("Invalid SOLAQUA dimension pair count")
    repeats = ndim // 2
    # Only this recording schema permits repeated layout entries. Compare all
    # descriptors byte-for-byte instead of trusting a convenient reshape.
    if p + 35 * repeats + 8 > len(raw):
        raise ValueError("Truncated ECHO layout")
    pair = bytes(raw[p:p+35])
    ln_h, label_h, rows, hs, ln_w, label_w, cols, ws = struct.unpack("<I6sIII5sII", pair)
    if (ln_h, label_h, ln_w, label_w) != (6, b"height", 5, b"width"):
        raise ValueError("Unrecognized SOLAQUA axis labels")
    size = rows * cols
    if (not rows or not cols or size > 4_194_304 or hs != size or ws not in (size, cols)
            or raw[p:p+35*repeats] != pair * repeats):
        raise ValueError("Inconsistent ECHO dimensions or strides")
    p += 35*repeats
    offset, count = struct.unpack_from("<2I", raw, p)
    if offset or count != size or len(raw) != p + 8 + 4*size:
        raise ValueError("ECHO payload length does not match its declared shape")
    field = np.frombuffer(raw[p+8:], dtype="<f4").reshape(rows, cols)
    if not np.isfinite(field).all() or np.any(field < 0):
        raise ValueError("Invalid return intensity")
    return Observation(sequence, seconds * 1_000_000_000 + ns, receipt_ns, frame_id, repeats, field)


def read_echo(path):
    """Stream only matching ECHO connections. Preserve timestamps and report bad records."""
    from rosbags.rosbag1 import Reader

    with Reader(Path(path)) as reader:
        matches = [c for c in reader.connections if c.topic == TOPIC]
        if not matches or any(c.msgtype != TYPE or c.digest != TYPE_HASH for c in matches):
            raise ValueError("Missing SOLAQUA ECHO topic or incompatible message definition")
        for _, receipt, payload in reader.messages(connections=matches):
            try:
                yield decode_record(payload, receipt)
            except ValueError as exc:
                raise ValueError(f"Rejected ECHO record at {receipt}: {exc}") from exc


def features(image):
    """Scale-insensitive intensity statistics on instrument-native, normalized axes."""
    x = np.asarray(image, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected a nonnegative finite return matrix")
    total = x.sum()
    radial = x.sum(axis=1)
    angular = x.sum(axis=0)
    # Fraction of the frame above 5% of its own peak. Empty frames stay empty.
    if total == 0:
        return {"zero_fraction": 1., "strongest_fraction": 0., "centroid_row": None,
                    "peak_row": None, "centroid_beam": None, "activity": None}
    maxval = x.max()
    active = x > maxval*.05
    return {"zero_fraction": float(np.mean(x == 0.)),
                "strongest_fraction": float(maxval / total),
                "centroid_row": float(radial @ np.linspace(0, 1, len(radial)) / total),
                "peak_row": float(radial.argmax() / (len(radial)-1)),
                "centroid_beam": float(angular @ np.linspace(0, 1, len(angular)) / total),
                "activity": float(active.mean())}


def summarize(records):
    """Compute streaming distributions without retaining gigabytes of raw imagery."""
    stamps, sequences, rows, repeats, sample = [], [], [], [], None
    shape = None
    for record in records:
        if shape is not None and record.image.shape != shape:
            raise ValueError("Split records at a range or layout change")
        shape = record.image.shape
        stamps.append(record.stamp_ns)
        sequences.append(record.sequence)
        repeats.append(record.layout_repeats)
        rows.append(features(record.image))
        if sample is None or (rows[-1].get("activity") or 0) > sample[0]:
            sample = (rows[-1].get("activity") or 0, record.image.copy(), record.sequence)
    if shape is None or sample is None or len(stamps) < 2 or min(np.diff(stamps)) <= 0:
        raise ValueError("Expected at least two increasing capture timestamps")
    summary = {
        "frames": len(stamps), "shape": list(shape), "sample_sequence": sample[2],
        "first_sequence": sequences[0], "last_sequence": sequences[-1],
        "sequence_discontinuities": int(np.count_nonzero(np.diff(sequences) != 1)),
        "layout_repeats": [min(repeats), max(repeats)],
        "hz": (len(stamps)-1)*1e9/(stamps[-1]-stamps[0]),
        "interval_ms_p05_p50_p95": np.percentile(np.diff(stamps)*1e-6, [5, 50, 95]).tolist(),
        "quantiles": {},
    }
    for key in rows[0]:
        values = [row[key] for row in rows if row[key] is not None]
        summary["quantiles"][key] = (np.percentile(values, [5, 50, 95]).tolist() if values else None)
    return summary, sample[1]

def read_net_ranges(path):
    """Read the campaign's estimated net distance, only while net lock is asserted."""
    from rosbags.rosbag1 import Reader

    estimates = []
    with Reader(Path(path)) as reader:
        links = [c for c in reader.connections if c.topic == "/navigation/plane_approximation"]
        if not links or any(c.digest != "fe9951f9eb8ea2cabc95eb500c11d848" for c in links):
            raise ValueError("Expected the SOLAQUA PlaneApproximation message")
        for _, _, raw in reader.messages(connections=links):
            _, sec, ns, n = struct.unpack_from("<4I", raw)
            pos = 16 + n
            if n > 4096 or pos+4 > len(raw):
                raise ValueError("Invalid plane estimate header")
            count, = struct.unpack_from("<I", raw, pos)
            pos += 4 + count * 4
            if pos + 32 != len(raw):
                raise ValueError("Invalid plane estimate body")
            _, distance, _, _, lock, _, _, _ = struct.unpack_from("<8f", raw, pos)
            if lock == 1. and np.isfinite(distance) and distance >= .2:
                estimates.append((sec*1_000_000_000+ns, distance))
    if len(estimates) < 2 or any(a[0] >= b[0] for a, b in itertools.pairwise(estimates)):
        raise ValueError("Expected ordered valid net distance estimates")
    return estimates


def compare_field(video_bag, data_bag, output, *, range_m=10., seed=0):
    """Compare native intensity statistics in one recorded and one virtual net pass.

    The virtual acoustic center follows estimated net standoff in a prescribed,
    normal-incidence sweep. This is a kinematic sensor test only. Unknown
    mounting offsets, net shape and instrument settings prevent metric pairing.
    """
    import hashlib
    import json

    import mujoco as mj

    from .echo import EchoConfig, Imager
    from .scene import SceneConfig, build

    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    estimates = read_net_ranges(data_bag)
    stamps = np.array([t for t, _ in estimates], dtype=np.int64)
    distances = np.array([d for _, d in estimates])
    recorded, _ = summarize(read_echo(video_bag))
    c = EchoConfig(bins=1024, beams=256, range_m=range_m, hz=recorded["hz"], seed=seed)
    scene = build(SceneConfig(vehicle="standard", tool="none", world="farm", seed=seed, cad=False))
    m = scene.model
    data, imager = mj.MjData(m), Imager(m, c)
    joint = data.joint("world_joint").qpos
    sensor = m.site("echo_site").pos
    net = sorted((g for i in range(m.ngeom) if (g := m.geom(i)).name.startswith("net_j_")),
                 key=lambda g: g.pos[0])
    if not net:
        raise ValueError("Missing effective net surfaces")

    hashes = {}
    for path in (video_bag, data_bag):
        with Path(path).open("rb") as stream:
            hashes[Path(path).name] = hashlib.file_digest(stream, "sha256").hexdigest()
    examples = []
    pairs = []
    from .field_review import optical_frames, write_timeline

    def matched():
        for record in read_echo(video_bag):
            t = record.stamp_ns
            j = int(stamps.searchsorted(t))
            if j == 0 or j >= len(stamps) or stamps[j] - stamps[j-1] > 250_000_000:
                continue
            yield record, np.interp(t-stamps[0], stamps-stamps[0], distances)

    def simulated():
        for record, d in matched():
            offset = (record.stamp_ns-stamps[0])*1e-9
            # Place the acoustic center on the normal of the corresponding
            # panel, distance d from its near surface. Keep the 5 deg pitch.
            x = 3. + offset * .2
            panel = min(net, key=lambda g: abs(g.pos[0] - x))
            tilt = 2 * np.arctan2(panel.quat[3], panel.quat[0])
            yaw = np.pi / 2 + tilt
            joint[3:] = (np.cos(yaw / 2), 0., 0., np.sin(yaw / 2))
            normal = np.array((np.cos(yaw), np.sin(yaw)))
            center = (x, panel.pos[1] + (x - panel.pos[0]) * np.tan(tilt))
            joint[:2] = center - normal * (panel.size[1] + d + sensor[0])
            joint[2] = -2. - sensor[2]
            data.time = offset
            mj.mj_forward(m, data)
            yield record, d, imager.capture(data, sequence=record.sequence).intensity

    def score():
        for record, d, intensity in simulated():
            if not examples or (abs(d-1.) < .01 and len(examples) == 1):
                examples.append((record.image.copy(), intensity.copy(), record.sequence, d))
            pairs.append(_comparison_features(record.image, intensity))
            yield Observation(record.sequence, record.stamp_ns, record.stamp_ns, c.site, 1, intensity)

    real, _ = summarize(item for item, _ in matched())
    synth, _ = summarize(score())
    report = {
        "source": "SOLAQUA https://arxiv.org/abs/2504.01790",
        "input_sha256": hashes,
        "input": [Path(video_bag).name, Path(data_bag).name],
        "recording": recorded, "field_overlap": real, "synthetic_overlap": synth,
        "estimated_net_distance_m_p05_p50_p95": np.percentile(distances, [5, 50, 95]).tolist(),
        "locked_plane_estimates": len(estimates), "unpaired": recorded["frames"]-real["frames"],
        "assumptions": {"virtual_range_m": range_m, "virtual_depth_m": 2., "sway_m_s": .2,
                        "incidence": "normal in azimuth, five degrees down", "scene_sha256": scene.digest, "seed": seed},
        "limits": "Processed instrument and uncalibrated linear synthetic images. "
                  "No instrument gain, range, timing, extrinsic or scene calibration. "
                  "Replay timestamps come from the source. Metrics use normalized array coordinates.",
    }
    report["held_out"] = _held_out_comparison(pairs)
    if report["held_out"].get("available"):
        # Replay the same seeds after fitting. Never retain every float image
        # or a second copy of the camera bag to produce a display.
        views = ((r.stamp_ns, r.sequence, d, r.image, intensity) for r, d, intensity in simulated())
        report["timeline"] = write_timeline(out / "timeline.html", views,
                                            report["held_out"]["display_floor_db"],
                                            optical_frames(video_bag))
    page = _comparison_html(report["held_out"], examples)
    if report["held_out"].get("available"):
        page = page.replace("<h1>ECHO image comparison</h1>", '<h1>ECHO image comparison</h1><p><a href="timeline.html">Open chronological comparison</a></p>')
    (out / "comparison.html").write_text(page, encoding="utf-8")
    for i, (a, b, sequence, distance) in enumerate(examples):
        np.savez_compressed(out / f"pair-{i}.npz", real=a, simulated=b,
                            sequence=sequence, estimated_standoff_m=distance)
    (out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


# Thresholds are in synthetic linear intensity units, not instrument units.
_FLOORS_DB = np.arange(-100., 1., 2.)


def _comparison_features(real, synthetic):
    """Compact per-frame data for chronological calibration and hold-out."""
    def profile(x):
        p = np.asarray(x, dtype=np.float64).sum(axis=1)
        # Interpolate cumulative energy so differing row counts remain comparable.
        cumulative = np.r_[0., np.cumsum(p)]
        if cumulative[-1] > 0:
            cumulative /= cumulative[-1]
        return np.diff(np.interp(np.linspace(0, 1, 65), np.linspace(0, 1, len(cumulative)), cumulative))

    # A normalized per-frame histogram is only a shape comparison, not calibration.
    def histogram(x):
        peak = float(np.max(x))
        normalized = x / peak if peak > 0 else np.zeros_like(x)
        return np.histogram(normalized, bins=np.linspace(0, 1, 33))[0] / x.size

    thresholds = 10 ** (_FLOORS_DB / 10)
    sorted_pixels = np.sort(np.asarray(synthetic).ravel())
    fractions = np.searchsorted(sorted_pixels, thresholds, side="left") / sorted_pixels.size
    return (float(np.mean(real == 0)), fractions, profile(real), profile(synthetic),
            histogram(real), histogram(synthetic), float(np.mean(synthetic == 0)))


def _held_out_comparison(pairs):
    if len(pairs) < 4:
        return {"available": False, "reason": "At least four matched frames are required."}
    n = len(pairs)
    split = max(2, n // 2)
    real_zero = np.array([p[0] for p in pairs])
    synth_zero = np.stack([p[1] for p in pairs])
    best = int(np.argmin(np.mean(np.abs(synth_zero[:split] - real_zero[:split, None]), axis=0)))
    raw_zero = np.array([p[6] for p in pairs])
    raw_error = np.abs(raw_zero[split:] - real_zero[split:])
    floor_error = np.abs(synth_zero[split:, best] - real_zero[split:])
    rp = np.stack([p[2] for p in pairs[split:]])
    sp = np.stack([p[3] for p in pairs[split:]])
    profile_error = .5 * np.abs(rp - sp).sum(axis=1)
    def summary(values):
        # Descriptive frame-level percentiles, not confidence intervals; frames are correlated.
        return {"mean": float(np.mean(values)), "p05_p50_p95": np.percentile(values, [5, 50, 95]).tolist()}
    return {"available": True, "fit_frames": split, "holdout_frames": n-split,
            "display_floor_db": float(_FLOORS_DB[best]),
            "fit_objective": "Minimize mean absolute zero-fraction difference on first half; display threshold applies only to synthetic intensity.",
            "raw_zero_fraction_abs_error": summary(raw_error),
            "display_floor_zero_fraction_abs_error": summary(floor_error),
            "raw_row_profile_total_variation": summary(profile_error),
            "holdout_mean_row_profile_measured": rp.mean(axis=0).tolist(),
            "holdout_mean_row_profile_simulated": sp.mean(axis=0).tolist(),
            "holdout_mean_absolute_row_profile_error": np.abs(rp - sp).mean(axis=0).tolist(),
            "holdout_mean_histogram_measured": np.mean([p[4] for p in pairs[split:]], axis=0).tolist(),
            "holdout_mean_histogram_simulated": np.mean([p[5] for p in pairs[split:]], axis=0).tolist(),
            "uncertainty": "Frame percentiles describe variation, not confidence intervals; adjacent frames are temporally correlated. One recording and one chronological split do not establish generalization."}


def _heatmap_png(image):
    """Encode every array sample as lossless grayscale PNG after display mapping.

    Each image has its own peak, square-root transfer and 8-bit quantization.
    PNG compression is lossless; the intensity-to-display mapping is not.
    """
    import base64
    import zlib

    x = np.asarray(image, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Expected a finite nonnegative image")
    peak = float(x.max())
    pixels = np.rint(np.sqrt(x / peak) * 255).astype(np.uint8) if peak else np.zeros(x.shape, np.uint8)
    raw = b"".join(b"\x00" + row.tobytes() for row in pixels)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", x.shape[1], x.shape[0], 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode("ascii"), peak


def _comparison_html(result, examples):
    import html

    def plot(title, a, b, xlabel, legend="blue measured / orange simulated"):
        maximum = max(max(a), max(b), 1e-12)
        def line(values):
            return " ".join(f"{40+540*i/(len(values)-1):.1f},{185-145*v/maximum:.1f}" for i, v in enumerate(values))
        return (f'<section class="chart"><h3>{html.escape(title)}</h3><svg viewBox="0 0 620 220" role="img" aria-label="{html.escape(title)}">'
                f'<path d="M40 35V185H580" fill="none" stroke="#aaa"/><polyline points="{line(a)}" fill="none" stroke="#52aaff" stroke-width="2"/>'
                f'<polyline points="{line(b)}" fill="none" stroke="#f7ad49" stroke-width="2"/>'
                f'<text x="40" y="205">{html.escape(xlabel)} (normalized 0–1)</text><text x="40" y="25">{html.escape(legend)}; vertical maximum {maximum:.3g}</text></svg></section>')

    def image(x, title):
        encoded, peak = _heatmap_png(x)
        return (f'<figure><figcaption><strong>{html.escape(title)}</strong><br>'
                f'{x.shape[0]} rows × {x.shape[1]} beams · independent peak {peak:.4g}</figcaption>'
                f'<div class="heatmap"><img src="data:image/png;base64,{encoded}" alt="{html.escape(title)}: full array, row increasing downwards and beam index increasing to the right"></div>'
                '<div class="axis">Beam index →</div><p class="small">Row index increases downward. Black = zero; white = this panel’s peak.</p></figure>')

    body = ''
    if result.get("available"):
        raw = result['raw_zero_fraction_abs_error']['mean']
        floor = result['display_floor_zero_fraction_abs_error']['mean']
        tv = result['raw_row_profile_total_variation']['mean']
        body += (f'<section><h2>Held-out discrepancy</h2><div class="cards">'
                 f'<div><span>Raw row profile · total variation</span><strong>{tv:.3f}</strong></div>'
                 f'<div><span>Raw zero-fraction absolute error</span><strong>{raw:.3f}</strong></div>'
                 f'<div><span>Display-floor zero-fraction error</span><strong>{floor:.3f}</strong></div></div>'
                 f'<p>First {result["fit_frames"]} matched frames fit a synthetic display floor of {result["display_floor_db"]:g} dB; '
                 f'the following {result["holdout_frames"]} frames are held out. Zero-fraction error is the absolute difference of the fractions of zero pixels. '
                 'Row profile total variation is half the sum of absolute differences between normalized row profiles; 0 means identical. '
                 'The floor affects display only and does not change raw metrics or simulated intensities.</p>'
                 '<p class="small">Frame-level percentiles are in comparison.json. Adjacent frames are correlated; these are descriptive percentiles, not confidence intervals. One recording and one chronological split do not establish generalization.</p></section>')
        body += '<section><h2>Held-out array statistics</h2><div class="charts">'
        body += plot('Mean row profile', result['holdout_mean_row_profile_measured'], result['holdout_mean_row_profile_simulated'], 'Row index')
        body += plot('Mean absolute row profile error', result['holdout_mean_absolute_row_profile_error'], [0.] * len(result['holdout_mean_absolute_row_profile_error']), 'Row index', 'blue absolute error / orange zero')
        body += plot('Intensity distribution', result['holdout_mean_histogram_measured'], result['holdout_mean_histogram_simulated'], 'Intensity / frame peak')
        body += '</div><p class="small">Profiles sum intensity across beams and normalize by each frame total. Histograms normalize each frame by its own peak; vertical values are the mean fraction of pixels in each bin. Coordinates are normalized array indices.</p></section>'
    else:
        body += '<section><h2>Held-out discrepancy unavailable</h2><p>At least four matched frames are required.</p></section>'
    if examples:
        a, b, sequence, _ = examples[0]
        body += ('<section><h2>Representative matched arrays</h2><p>Illustrative sequence '
                 f'{sequence}; these examples may belong to the fit portion. No array registration is implied. '
                 'Each full-resolution sample is encoded in a lossless PNG after independently mapping its value to '
                 '8-bit grayscale as 255 × √(value / panel peak), rounded to the nearest integer. '
                 'This display transfer and quantization discard intensity precision; PNG compression does not. '
                 'No pooling or display threshold is applied. Browser scaling may blend pixels.</p><div class="images">'
                 + image(a, 'Measured processed image') + image(b, 'Simulated linear intensity') + '</div></section>')
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ECHO offline comparison</title>'
            '<style>:root{color-scheme:dark}*{box-sizing:border-box}body{background:#0c1620;color:#e8eff5;font:16px/1.55 system-ui,sans-serif;max-width:1100px;margin:auto;padding:2rem 1.25rem}h1,h2,h3{line-height:1.2}h1{font-size:clamp(2rem,5vw,3.2rem)}h2{margin-top:2.5rem}a{color:#84c9ff}.eyebrow{color:#88c6dc;text-transform:uppercase;letter-spacing:.12em;font-size:.8rem}.notice{border-left:4px solid #eeb45b;background:#29303a;padding:1rem 1.25rem}.cards,.charts,.images{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:1rem}.cards>div,.chart,figure{background:#172735;border:1px solid #304656;border-radius:.6rem;padding:1rem;margin:0}.cards span,.small{color:#b4c5d0;font-size:.88rem}.cards strong{display:block;font-size:2rem;color:#f8c072}svg{width:100%;background:#10202d}text{fill:#d1dce3;font:12px sans-serif}figure strong{font-size:1.05rem}.heatmap{margin-top:.8rem;background:#000;text-align:center;height:min(70vh,700px)}.heatmap img{height:100%;max-width:100%;object-fit:contain;image-rendering:pixelated}.axis{text-align:center;color:#b4c5d0;font-size:.85rem}</style></head><body>'
            '<p class="eyebrow">Offline analysis · synthetic versus recorded</p><h1>ECHO image comparison</h1>'
            '<div class="notice"><strong>Interpretation limit.</strong> Measured images are processed; simulated intensities are uncalibrated. Unknown recorded range, gain, orientation, mounting and scene geometry preclude metric registration or amplitude comparison. Normalized array coordinates do not establish port or starboard.</div>'
            + body + '<footer><h2>Sources and use</h2><p>Recorded data: <a href="https://data.sintef.no/feature/fe-a8f86232-5107-495e-a3dd-a86460eebef6">SINTEF SOLAQUA dataset and usage terms</a>; context: <a href="https://arxiv.org/abs/2504.01790">SOLAQUA paper</a>. Consult the dataset page for its license and reuse conditions. Synthetic images are generated by this project. See comparison.json for assumptions, source filenames and numerical results.</p></footer></body></html>')
