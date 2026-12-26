"""Simulation time shared by native sensors and optional middleware adapters."""

import math


MOUNTED_CAMERA_PERIOD_NS = 200_000_000


def to_nanoseconds(seconds: float) -> int:
    """Round a finite, nonnegative simulator timestamp to the nearest nanosecond."""
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"invalid simulation timestamp: {seconds!r}")
    return round(seconds * 1_000_000_000)


def camera_frame_current(capture_s: float, now_ns: int) -> bool:
    """Use the same half-open exposure window at publication and HTTP lookup."""
    return 0 <= now_ns - to_nanoseconds(capture_s) < MOUNTED_CAMERA_PERIOD_NS


def clock_for(owner):
    """Use the same clock whether the first consumer is a publisher or a snapshot."""
    clock = getattr(owner, "simulation_clock", None)
    if clock is None:
        clock = owner.simulation_clock = SimulationClock()
    return clock


class SimulationClock:
    """Observe physics time without consulting the wall clock or a ROS node.

    The first run has epoch zero. Each backward jump starts a new epoch.
    A pause leaves both fields unchanged. Sequence counters belong to the
    publisher session and are independent of the simulation epoch.
    """

    def __init__(self):
        self.epoch = 0
        self.sim_ns = 0

    def update(self, seconds: float) -> None:
        """Advance to a physics snapshot, counting rewinds before publication."""
        now = to_nanoseconds(seconds)
        if now < self.sim_ns:
            self.epoch += 1
        self.sim_ns = now

    def packet(self) -> dict:
        """Return the transport-independent clock reading."""
        return {"sim_ns": self.sim_ns, "epoch": self.epoch}
