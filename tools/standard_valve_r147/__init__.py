"""Opt-in calibrated transfer for the Standard gripper valve task."""

__all__ = ["CalibratedValveEnv"]


def __getattr__(name):
    """Allow discovery and CLI help in environments without the simulator."""
    if name != "CalibratedValveEnv":
        raise AttributeError(name)
    from .env import CalibratedValveEnv
    return CalibratedValveEnv
