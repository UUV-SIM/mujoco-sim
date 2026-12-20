"""Named propulsion layout shared by live station frames and composed scenes."""
from functools import lru_cache


@lru_cache(maxsize=128)
def channel_indices(actuators: tuple[str, ...], propulsion: tuple[str, ...]) -> tuple[int, ...]:
    """Return indices in mixer order, rejecting partial or ambiguous mappings."""
    if (not propulsion or not all(actuators) or len(set(actuators)) != len(actuators)
            or len(set(propulsion)) != len(propulsion)):
        raise ValueError("Actuator and propulsion channels must be uniquely named")
    by_name = {name: i for i, name in enumerate(actuators)}
    missing = set(propulsion).difference(by_name)
    if missing:
        raise ValueError(f"Missing propulsion channels: {sorted(missing)}")
    return tuple(by_name[name] for name in propulsion)


def frame_thrust(frame, actuators, propulsion):
    """Decode [sim time, contacts, qpos..., ctrl...] without mixing in tool commands."""
    if frame is None:
        return None
    if len(frame) < 2 + 7 + len(actuators):
        raise ValueError("Incomplete local vehicle frame")
    indices = channel_indices(tuple(actuators), tuple(propulsion))
    controls = frame[len(frame) - len(actuators):]
    return controls[list(indices)].round(3).tolist()
