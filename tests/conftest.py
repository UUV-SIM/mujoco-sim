"""Build the native runner with real MuJoCo state and no external services."""

from functools import wraps
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


def _array_key(array):
    if array is None:
        return None
    array = np.asarray(array)
    return array.dtype.str, array.shape, sha256(array.tobytes()).hexdigest()


@pytest.fixture(scope="session", autouse=True)
def process_each_mesh_once():
    """Reuse parsed OBJ files and mesh mass properties, which otherwise dominate the test time.

    Newton already copies every mesh that it takes from its own cache, which
    lasts for one import. The key of a parsed file holds its content, because
    scenes copy their meshes to temporary folders. Files that name a material
    library or use a texture are not reused. The key of the mass properties
    holds all arguments of the calculation, with arrays by content.
    """
    if find_spec("newton") is None:
        yield
        return
    # Fail when an upgrade moves this private module, instead of parsing again.
    from newton._src.utils import import_mjcf

    load, parsed = import_mjcf.load_meshes_from_file, {}
    weigh, weighed = import_mjcf._mesh_mass_properties, {}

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

    @wraps(weigh)
    def reuse_properties(vertices, faces, mode, maxhullvert, hull_vertices=None):
        key = mode, maxhullvert, _array_key(vertices), _array_key(faces), _array_key(hull_vertices)
        if key not in weighed:
            weighed[key] = weigh(vertices, faces, mode, maxhullvert, hull_vertices)
        if weighed[key] is None:
            return None
        mass, com, inertia = weighed[key]
        return mass, com.copy(), inertia.copy()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(import_mjcf, "load_meshes_from_file", reuse)
        patch.setattr(import_mjcf, "_mesh_mass_properties", reuse_properties)
        yield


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
