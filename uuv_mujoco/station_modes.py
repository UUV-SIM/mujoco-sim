"""Nonblocking ArduSub mode changes for a private, managed SITL station."""

import json
from queue import Empty, SimpleQueue
import time

from .bridge.plant_link import MAX_AGE
from .sim.transport.ardusub_modes import ARDUSUB_MODE_FALLBACKS

_SET_MODE = 176  # MAV_CMD_DO_SET_MODE
_CUSTOM_MODE = 1  # MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
_MODES = {number: name for name, number in ARDUSUB_MODE_FALLBACKS.items()}


def _heartbeat(sub, max_age=MAX_AGE):
    if not getattr(sub, "_plant_socket", None):
        return None
    try:
        packet = sub.read("HEARTBEAT", timeout=0, max_age=max_age)
    except TimeoutError:
        return None
    if (not isinstance(packet, dict) or packet.get("type") != 12 or packet.get("autopilot") != 3
            or type(packet.get("custom_mode")) is not int or not 0 <= packet["custom_mode"] < 2**32
            or type(packet.get("base_mode")) is not int or not packet["base_mode"] & _CUSTOM_MODE):
        return None
    return packet


def _ack_error(reply, system):
    if reply is None:
        return "No command acknowledgment"
    if (getattr(reply, "message_name", None) == "COMMAND_ACK" and getattr(reply, "system_id", None) == system
            and getattr(reply, "component_id", None) == 1):
        try:
            ack = json.loads(getattr(reply, "fields_json", ""))
        except (ValueError, TypeError):
            ack = None
        if isinstance(ack, dict) and ack.get("command") == _SET_MODE and type(ack.get("result")) is int:
            return f"ArduSub rejected the change ({ack['result']})" if ack["result"] else ""
    return "Invalid command acknowledgment"


class FlightModes:
    """Track one request. Only an FCU heartbeat can supply the displayed mode."""

    def __init__(self):
        self.pending = None
        self.error = ""
        self._error_until = 0.
        self._last_stamp = -1.

    def request(self, sub, name, armed, stamp):
        """Dispatch one named mode without blocking stick refreshes or emergency stops."""
        if (self.pending or stamp <= self._last_stamp or not isinstance(name, str)
                or name not in ARDUSUB_MODE_FALLBACKS):
            return
        packet = _heartbeat(sub)
        if (not packet or bool(packet["base_mode"] & 128) != armed
                or packet["custom_mode"] == ARDUSUB_MODE_FALLBACKS[name]):
            return

        from mavsdk.plugins.mavlink_direct import MavlinkDirectResult, MavlinkMessage

        fields = dict(command=_SET_MODE, param1=_CUSTOM_MODE, param2=ARDUSUB_MODE_FALLBACKS[name],
                      target_system=sub._sysid, target_component=1)
        command = MavlinkMessage(message_name="COMMAND_LONG", target_system_id=sub._sysid,
                                 target_component_id=1, fields_json=json.dumps(fields))

        def receive(result, reply, inbox):
            # MAVSDK calls back on its own thread. Late replies stay in their original queue.
            inbox.put(reply if result == MavlinkDirectResult.SUCCESS else None)

        self.pending, self.error = name, ""
        self._last_stamp = stamp
        self._started = time.monotonic()
        self._inbox = SimpleQueue()
        self._accepted = False
        try:
            sub._direct.send_command_async(command, receive, self._inbox)
        except (RuntimeError, OSError):
            self._finish("Could not send the mode command")

    def _finish(self, error):
        self.error = f"{self.pending} · {error}" if error else ""
        self._error_until = time.monotonic() + 6.
        self.pending = None

    def poll(self, sub):
        """Require a matching ACK and a post-request heartbeat, in either arrival order."""
        if not self.pending:
            return
        age = time.monotonic() - self._started
        if age >= 3.:
            self._finish("Mode change not confirmed")
            return
        if not self._accepted:
            try:
                reply = self._inbox.get_nowait()
            except Empty:
                return
            error = _ack_error(reply, sub._sysid)
            if error:
                self._finish(error)
                return
            self._accepted = True
        packet = _heartbeat(sub, min(age, MAX_AGE))
        if packet and packet["custom_mode"] == ARDUSUB_MODE_FALLBACKS[self.pending]:
            self._finish("")

    def display(self, sub, row):
        """Expose the current observation separately from progress and recent errors."""
        packet = _heartbeat(sub) if row["online"] else None
        code = packet["custom_mode"] if packet else None
        row["flight_mode"] = _MODES.get(code, f"Mode {code}") if code is not None else None
        row["mode_pending"] = self.pending
        row["mode_stamp"] = self._last_stamp
        row["mode_error"] = self.error if time.monotonic() < self._error_until else ""
