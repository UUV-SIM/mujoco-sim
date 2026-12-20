"""In-process session compatibility and binary packets for existing consumers."""
from __future__ import annotations

import json
import struct
from urllib.parse import urlsplit

from .session import Session
from .web_assets import field_reports, web_response


def _binary(meta, pixels):
    header = json.dumps(meta, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(header)) + header + pixels


def echo_packet(frame, epoch, delivered_s=None):
    c = frame.config
    return _binary({"kind": "f32le", "epoch": epoch, "seq": frame.sequence, "captured": frame.capture_s,
                        "wave_return": frame.arrival_s,
                        "arrival": frame.arrival_s if delivered_s is None else delivered_s,
                        "valid": frame.valid, "bins": c.bins, "beams": c.beams,
                        "field": c.fov_deg, "khz": c.frequency_khz, "near": c.min_range_m, "far": c.range_m,
                        "hz": c.hz, "site": frame.sensor_frame, "parent": frame.parent_frame,
                        "profile": frame.config_hash, "sensor_epoch": frame.epoch},
                   frame.intensity.astype("<f4", copy=False).tobytes())


class Station:
    """In-memory controls for offline callers. Only Console opens a listener."""

    def __init__(self, args, config, profile):
        self.args = args
        self.port = args.port
        self.reports = field_reports(getattr(args, "field_review", None))
        self.session = Session(config, profile, args.trace, engine=getattr(args, "engine", None),
                               device=getattr(args, "device", "cpu"), controller=getattr(args, "controller", None),
                               physics_profile=getattr(args, "profile", None) or "bluerov2_cfd")
        self.reference = (None if args.trace or getattr(args, "no_camera", False)
                          else getattr(args, "reference", None))

    def request(self, ws, request):
        host = request.headers.get("Host")
        if host not in (f"127.0.0.1:{self.port}", f"localhost:{self.port}"):
            return ws.respond(403, "Localhost only")
        path = urlsplit(request.path).path
        if path not in self.reports:
            return ws.respond(404, "Not found")
        return web_response(ws, path, self.reports)

    def update(self):
        """Request one offline interval. The session owns both the clock and replay."""
        self.session.advance()

    def close(self):
        self.session.pause(abort=True)
        self.session.close()


async def serve(args, config, profile, *, private=None):
    """Adapt the original coroutine API to the same local station lifecycle."""
    from dataclasses import replace
    from ..simulator import parser, run_station
    from ..station_setup import Setup

    if private is not None:
        raise ValueError("Use the shared local station instead of a private worker")
    options = parser().parse_args([])
    vars(options).update(vars(args))
    options.requested_profile = options.profile
    setup = None
    if options.trace is None:
        setup = Setup.from_scene(config, profile)
        if options.controller == "direct-force":
            if options.dt not in (None, .0005):
                raise ValueError("Live SITL requires --dt 0.0005")
            setup = replace(setup, direct_force_dt=.0005)
        options.profile = setup.resolve_profile(options.requested_profile, options.engine, options.device)
    await run_station(options, setup)
