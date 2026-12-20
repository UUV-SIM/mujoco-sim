"""Serve map thumbnails and sandboxed field reports for the shared station."""
import os
from pathlib import Path

_WEB = Path(__file__).with_name("web")


def field_reports(directory):
    reports = {}
    if directory is not None:
        for name in ("comparison.html", "timeline.html"):
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Missing or invalid field review file {name}")
            reports["/field/" + name] = path
    return reports


def web_response(ws, path, reports):
    from websockets.datastructures import Headers
    from websockets.http11 import Response

    if path in reports:
        # Reports are inert with respect to the control and simulation
        # sockets. Only local timeline controls and embedded images run.
        # Avoid retaining the full image timeline in both processes.
        try:
            fd = os.open(reports[path], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                content = stream.read()
        except OSError:
            return ws.respond(404, "Report unavailable")
        headers = Headers({"Content-Type": "text/html; charset=utf-8",
                           "Content-Security-Policy": "sandbox allow-scripts; default-src 'none'; "
                           "img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                           "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
                           "Referrer-Policy": "no-referrer", "Cache-Control": "no-store",
                           "Content-Length": str(len(content)), "Connection": "close"})
        return Response(200, "OK", headers, content)
    if path.startswith("/maps/"):
        from .scene import WORLDS
        if path not in {f"/maps/{name}.jpg" for name in WORLDS}:
            return ws.respond(404, "Not found")
        content = (_WEB / path[1:]).read_bytes()
        return Response(200, "OK", Headers({"Content-Type": "image/jpeg", "Connection": "close",
                        "Content-Length": str(len(content)), "Cache-Control": "private, max-age=3600",
                        "X-Content-Type-Options": "nosniff"}), content)
    return ws.respond(404, "Not found")
