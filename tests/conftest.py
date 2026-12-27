"""Build the native runner with real MuJoCo state and no external services."""

from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="session", autouse=True)
def parse_each_mesh_once():
    """Reuse parsed OBJ files between imports, which otherwise dominate the test time.

    Newton already copies every mesh that it takes from its own cache, which
    lasts for one import. The key holds the file content, because scenes copy
    their meshes to temporary folders. Files that name a material library or
    use a texture are not reused.
    """
    if find_spec("newton") is None:
        yield
        return
    # Fail when an upgrade moves this private module, instead of parsing again.
    from newton._src.utils import import_mjcf

    load, parsed = import_mjcf.load_meshes_from_file, {}

    def reuse(filename, **options):
        path = Path(filename)
        if path.suffix.lower() != ".obj" or not path.is_file():
            return load(filename, **options)
        content = path.read_bytes()
        if (b"mtllib" in content or options.get("override_color") is None
                or options.get("override_texture") is not None):
            return load(filename, **options)
        values = {k: v.tolist() if hasattr(v, "tolist") else v for k, v in options.items()}
        key = sha256(content).hexdigest(), repr(sorted(values.items()))
        if key not in parsed:
            parsed[key] = load(filename, **options)
        return parsed[key]

    import_mjcf.load_meshes_from_file = reuse
    yield
    import_mjcf.load_meshes_from_file = load


@pytest.fixture
def simulator(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "uuv_mujoco"
    monkeypatch.syspath_prepend(str(root))
    import run_uuv_mujoco as runner

    monkeypatch.setenv("UUV_MUJOCO_FAULTHANDLER", "0")
    monkeypatch.delenv("UUV_RUN_MODE", raising=False)
    monkeypatch.delenv("UUV_REMOTE_VIEW_DIR", raising=False)

    def build(*extra_args):
        setup = {}
        monkeypatch.setattr(sys, "argv", [runner.__file__, "--headless", *extra_args])
        monkeypatch.setattr(runner, "run_configured_simulation_loop", setup.update)
        runner.main()
        initial = setup["initial_setup"]
        return SimpleNamespace(
            model=initial.model, data=initial.data, state=initial,
            thruster_actuator=setup["physics_setup"].physics.thruster_actuator_runtime,
            steps=setup["step_setup"], controls=setup["control_setup"],
        )

    return build


@pytest.fixture
def small_valve_batch(monkeypatch):
    """Accept 6 GiB of free host memory instead of the 20 GiB for full batches.

    The tests use at most 10 worlds and peaked at 4.2 GiB. The guard itself
    stays as it is, because checkpoint identities include its source file.
    """
    from tools.standard_valve_gpu import physical_assembly

    measure = physical_assembly.memory

    def memory(device):
        free = measure(device)
        return {**free, "host_available": free["host_available"] + (14 << 30)}

    monkeypatch.setattr(physical_assembly, "memory", memory)
