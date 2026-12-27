"""Build the native runner with real MuJoCo state and no external services."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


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
