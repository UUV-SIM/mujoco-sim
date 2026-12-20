"""One rigid solver for the runner, station, and offline tools."""

DEFAULT_ENGINE = "newton-mujoco"
ENGINES = (DEFAULT_ENGINE,)


def require_engine(value=None):
    """Accept omission or the canonical ID, rejecting obsolete stored choices."""
    if value is not None and (not isinstance(value, str) or value != DEFAULT_ENGINE):
        raise ValueError(f"Unsupported engine {value!r}. Use {DEFAULT_ENGINE}")
    return DEFAULT_ENGINE


def select_engine(args, *, replay=False):
    """Transport, vehicle, fluid model and replay never select a different solver."""
    return require_engine(getattr(args, "engine", None))


def _use_cuda_graph(engine, device, requested):
    """Resolve graph capture without changing the requested device."""
    require_engine(engine)
    if device not in ("cpu", "cuda"):
        raise ValueError("Choose device cpu or cuda")
    if device == "cuda":
        return requested is not False
    if requested:
        raise ValueError("--cuda-graph requires --device cuda")
    return False
