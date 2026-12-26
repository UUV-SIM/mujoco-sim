"""Read-only, latest-only delivery to the live optical photo panel."""

import asyncio
import json
import time

from .bridge.simulation_clock import to_nanoseconds
from .station_sensors import current_sample


class _Wake:
    """Coalesce transport callbacks without queuing images or blocking Zenoh."""

    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.event = asyncio.Event()
        self.queued = False
        self.reset = False

    def __call__(self, reset):
        if reset:
            self.reset = True
        if not self.queued and not self.loop.is_closed():
            self.queued = True
            try:
                self.loop.call_soon_threadsafe(self.event.set)
            except RuntimeError:
                # The last client and its event loop may have just closed.
                if not self.loop.is_closed():
                    raise


def _elapsed_ms(pilot, packet):
    """Count time since this exact packet arrived, even across panel reconnects."""
    receipts = pilot._photo_receipts.get("sensor_" + packet["id"], ())
    received = next((stamp for row, stamp in receipts if row is packet), None)
    now = time.monotonic()
    if received is None or not 0 <= received <= now:
        return None
    delay = to_nanoseconds(packet["delivered_s"]) - to_nanoseconds(packet["capture_s"])
    return (delay + to_nanoseconds(now) - to_nanoseconds(received)) / 1_000_000


async def _photos(console, ws):
    source, pilot = console.simulation, console.pilot
    if not source or console.replay or len(pilot._photo_listeners) >= 8:
        return
    mounts = [m for m in source.setup.sensor_mounts if m.camera_mode != "light"]
    if not mounts:
        return
    generation = source.generation
    wake = _Wake()
    pilot._photo_listeners += (wake,)
    wake.event.set()
    last = {}
    try:
        while True:
            async with asyncio.timeout(.5):
                await wake.event.wait()
            wake.event.clear()
            wake.queued = False
            if (wake.reset or console.configuring or console.replay or console.simulation is not source
                    or console.pilot is not pilot or source.generation != generation
                    or ws.close_code is not None or not console.clients):
                return
            for mount in mounts:
                packet = current_sample(pilot, mount)
                if packet is None or packet["seq"] <= last.get(mount.id, -1):
                    continue
                if packet["run"] != pilot.run_id or packet["generation"] != pilot._mount_generation:
                    return
                clock = pilot.latest["clock"]
                if to_nanoseconds(packet["delivered_s"]) > clock["sim_ns"]:
                    continue
                image = packet["values"].get("jpeg")
                if not (packet["valid"] and isinstance(image, str) and 0 < len(image) <= 2_000_000):
                    image = None
                event = {k: packet[k] for k in ("run", "epoch", "generation", "id", "seq", "frame",
                                                "capture_s", "arrival_s", "delivered_s")}
                sent_ms = time.time_ns() // 1_000_000
                elapsed_ms = _elapsed_ms(pilot, packet)
                if elapsed_ms is None or elapsed_ms >= 550:
                    image = None
                event.update(setup=generation, sim=clock["sim_ns"], elapsed_ms=elapsed_ms,
                             sent_ms=sent_ms, jpeg=image)
                payload = json.dumps(event, allow_nan=False, separators=(",", ":"))
                # The clock may have advanced during serialization. Never queue a
                # second image behind a slow send or replay an expired snapshot.
                if wake.reset or current_sample(pilot, mount) is not packet:
                    continue
                last[mount.id] = packet["seq"]
                async with asyncio.timeout(.2):
                    await ws.send(payload)
    except asyncio.TimeoutError:
        return
    finally:
        pilot._photo_listeners = tuple(w for w in pilot._photo_listeners if w is not wake)
