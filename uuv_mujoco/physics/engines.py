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


def warp_plant(driver, device, graph=None):
    """Check the actual rigid model and MJWarp buffers independently of load ownership."""
    plant = driver.plant if getattr(driver, "resident_loads", False) else driver
    actual = getattr(plant, "device", None)
    if device not in ("cpu", "cuda") or actual is None or str(actual).split(":")[0] != device:
        raise ValueError("Actual physics driver does not match requested device")
    if (plant.solver.use_mujoco_cpu or plant.solver.model.device != actual
            or plant.data is not plant.solver.mjw_data or plant.data.qpos.device != actual
            or actual.is_cuda != (device == "cuda")):
        raise ValueError("Expected a matching Newton MJWarp solver and device")
    if (graph is not None and driver.graph != graph) or (device == "cpu" and driver.graph):
        raise ValueError("CUDA graph differs from the requested configuration")
    return plant
