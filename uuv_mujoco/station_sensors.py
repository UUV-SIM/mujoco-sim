"""Station-side routing for read-only measurements on a single assembly."""
from __future__ import annotations

import math

from .bridge.simulation_clock import camera_frame_current
from .sensor_layout import SensorMount


def streams(mounts: tuple[SensorMount, ...]) -> dict[str, SensorMount]:
    """Subscribe only to explicitly configured flat topics."""
    return {"sensor_" + mount.id: mount for mount in mounts}


def _finite(value):
    if isinstance(value, dict):
        return all(map(_finite, value.values()))
    if isinstance(value, list):
        return all(map(_finite, value))
    return not isinstance(value, float) or math.isfinite(value)


def matches_sample(mount: SensorMount, packet: dict) -> bool:
    """Check identity, timestamps and JSON safety before display or playback."""
    capture, arrival = packet.get("capture_s"), packet.get("arrival_s")
    if (packet.get("id") != mount.id or packet.get("kind") != mount.kind
            or packet.get("role") != mount.role or type(packet.get("valid")) is not bool
            or type(packet.get("generation")) is not int or packet["generation"] < 0
            or type(packet.get("epoch")) is not int or packet["epoch"] < 0
            or not isinstance(packet.get("run"), str) or packet.get("frame") != mount.name
            or not isinstance(packet.get("units"), dict) or not isinstance(packet.get("values"), dict)
            or type(capture) not in (int, float) or type(arrival) not in (int, float)
            or type(packet.get("delivered_s")) not in (int, float)
            or not 0 <= capture <= arrival <= packet["delivered_s"] < float("inf")):
        return False
    try:
        return _finite(packet)
    except RecursionError:
        return False


def current_sample(pilot, mount: SensorMount) -> dict | None:
    """Hold future arrivals until the corresponding clock packet reaches the UI."""
    key = "sensor_" + mount.id
    clock = pilot.latest.get("clock", {})
    now = clock.get("sim_ns")
    packet = pilot.latest.get(key)
    if not packet or type(now) is not int or not pilot.fresh("clock") or not pilot.fresh(key):
        return None
    limit = now * 1.e-9 + 1.e-9
    if packet["delivered_s"] > limit:
        packet = getattr(pilot, "mount_snapshot", {}).get(key)
    if packet and packet["epoch"] == clock.get("epoch") and packet["delivered_s"] <= limit:
        if mount.kind == "camera" and not camera_frame_current(packet["capture_s"], now):
            return None
        return packet
    return None


def current_samples(pilot, mounts: tuple[SensorMount, ...]) -> dict[str, dict]:
    """Keep camera and imager bytes off the operator control socket."""
    samples = {}
    for mount in mounts:
        packet = current_sample(pilot, mount)
        if packet is None:
            continue
        if mount.kind == "ping360" and isinstance(packet["values"].get("profile"), list):
            values = packet["values"].copy()
            profile = values.pop("profile")
            values["bins"] = len(profile)
            values["peak"] = max((x for x in profile if type(x) in (int, float)), default=None)
            packet = dict(packet, values=values)
        if "jpeg" in packet["values"]:
            values = packet["values"].copy()
            image = values.pop("jpeg")
            packet = dict(packet, values=values, image=bool(image and packet["valid"]))
        samples[mount.id] = packet
    return samples
