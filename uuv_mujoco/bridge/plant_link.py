"""Private, non-blocking datagrams between one local SITL supervisor and its plant.

The MAVSDK owner forwards validated ArduSub heartbeats. Only the local renderer
can request visual joint transforms. Neither direction uses a public topic.
"""
import math
import struct
import time

import numpy as np

HEARTBEAT = struct.Struct("<dBI")
MISSION_PACKET = struct.Struct("<4sdQ??")
MAX_AGE = 2.5
# Valid legacy display frames always start with a nonnegative simulation time.
STATE_V1 = -1.


def split_frame(packet):
    """Unpack one atomic diagnostic snapshot without changing the renderer ABI."""
    if not len(packet) or packet[0] != STATE_V1:
        return packet, None
    if len(packet) < 5 or not np.isfinite(packet).all():
        raise RuntimeError("Invalid local state header")
    nv, steps, contact_steps, peak = map(int, packet[1:5])
    if (not np.array_equal(packet[1:5], [nv, steps, contact_steps, peak])
            or not 6 <= nv <= len(packet)-14 or not 0 <= contact_steps <= steps or peak < 0):
        raise RuntimeError("Invalid local state counters")
    return packet[5+nv:], (steps, contact_steps, peak, packet[5:5+nv])



def forward_heartbeat(sock, packet, received):
    """Forward FCU state only, never infer authority from a requested command."""
    if packet.get("type") != 12 or packet.get("autopilot") != 3:
        return
    try:
        sock.send(HEARTBEAT.pack(received, packet["base_mode"], packet["custom_mode"]))
    except (OSError, KeyError, struct.error):
        # A missing packet cannot refresh the receiver's authorization.
        return


class PlantLink:
    """Consume FCU heartbeats and optionally provide render frames to the parent."""

    def __init__(self, sock, render=False):
        self.sock = sock
        self.sock.setblocking(False)
        self.render = render
        self.solver_counts = None
        self.last = -math.inf
        self.armed_since = -math.inf
        self.frame_t = -math.inf
        self.armed = False
        self.mode = None
        self.mission_stamp = -math.inf
        self.mission_token = 0
        self.retired_token = 0
        self.recording = False
        self.reference = False

    def poll(self, transport, now=None):
        """Fail closed during startup, after a disconnect or on stale state."""
        now = time.monotonic() if now is None else now
        while True:
            try:
                packet = self.sock.recv(64)
            except BlockingIOError:
                break
            except OSError:
                self.armed = False
                break
            if len(packet) != HEARTBEAT.size:
                if self._auxiliary(packet, now):
                    continue
                self.armed = False
                break
            stamp, flags, mode = HEARTBEAT.unpack(packet)
            if not (self.last < stamp <= now and now - stamp <= MAX_AGE):
                continue
            if flags & 128 and (not self.armed or stamp - self.last > MAX_AGE):
                self.armed_since = stamp
            if not flags & 128 or mode != 19 or stamp - self.last > MAX_AGE:
                self.retire()
            self.last, self.armed, self.mode = stamp, bool(flags & 128), mode
        ready = 0 <= now - self.last <= MAX_AGE
        transport._sitl_vehicle_armed = ready and self.armed
        transport._sitl_vehicle_mode = ("MANUAL" if self.mode == 19 else str(self.mode)) if ready else ""

    def retire(self):
        """Prevent delayed renewals from restarting a terminated session."""
        self.retired_token = self.mission_token

    def _auxiliary(self, packet, now) -> bool:
        if len(packet) != MISSION_PACKET.size:
            return False
        tag, stamp, token, active, recording = MISSION_PACKET.unpack(packet)
        if tag != b"MISS":
            return False
        if self.mission_stamp < stamp <= now and now - stamp < .25 and token >= self.mission_token:
            if stamp - self.mission_stamp >= .25:
                self.retire()
            self.mission_stamp, self.mission_token = stamp, token
            self.recording = recording
            if not active or not self.armed or self.mode != 19 or stamp <= self.armed_since:
                self.retire()
        return True

    def draw(self, data):
        """Sample the physics configuration at 25 Hz for display only."""
        if not self.render or 0 <= data.time - self.frame_t < .04 - 1e-8:
            return
        self.frame_t = data.time
        frame = ([data.time, data.ncon], data.qpos, data.ctrl)
        counts = self.solver_counts
        if counts is not None:
            header = [STATE_V1, len(data.qvel), counts["steps"], counts["contact_steps"], counts["max_contacts"]]
            frame = (header, data.qvel, *frame)
        frame = np.concatenate(frame)
        try:
            self.sock.send(frame.astype("<f8", copy=False).tobytes())
        except OSError:
            pass  # Rendering must never block or stop a physics step.

    def close(self):
        """Release the inherited socket."""
        self.sock.close()
