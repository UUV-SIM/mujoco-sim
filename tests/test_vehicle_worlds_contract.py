"""Host-side batch scheduler contract checks without a CUDA device."""
from types import SimpleNamespace
import numpy as np
import pytest
from tools.vehicle_worlds import BatchRunner, seeded_inputs


def test_seeded_command_width_and_validation():
    seeds, inputs = seeded_inputs(2, 21, 7, motors=8)
    assert seeds.shape == (2,)
    assert inputs.shape == (2, 2, 8)
    with pytest.raises(ValueError):
        seeded_inputs(2, 21, 7, motors=0)


def test_schedule_width_and_seed_validation():
    plant = SimpleNamespace(worlds=2, device='cpu', motors=SimpleNamespace(nu=3))
    BatchRunner(plant, [1, 2], commands=np.zeros((1, 2, 3), np.float32))
    with pytest.raises(ValueError):
        BatchRunner(plant, [1.5, 2], commands=np.zeros((1, 2, 3), np.float32))
    with pytest.raises(ValueError):
        BatchRunner(plant, [1, 2], commands=np.zeros((1, 2, 6), np.float32))


def test_group_setups_preserves_original_world_indices():
    from tools.vehicle_worlds import group_setups
    from uuv_mujoco.station_setup import Setup
    a, b = Setup(), Setup(vehicle='scout', tool='none')
    groups = group_setups([a, b, a], lambda setup, indices: (setup, indices))
    assert groups == [((0, 2), (a, (0, 2))), ((1,), (b, (1,)))]
    with pytest.raises(ValueError):
        group_setups([], lambda *_: None)


@pytest.mark.parametrize("bad", [True, 1.5, 0, 3])
def test_graph_size_must_be_a_supported_integer(bad):
    plant = SimpleNamespace(worlds=1, device="cpu", motors=SimpleNamespace(nu=3))
    with pytest.raises(ValueError, match="Graph steps"):
        BatchRunner(plant, [9], graph_steps=bad)


def test_schedule_rejects_finite_host_values_that_overflow_device_precision():
    plant = SimpleNamespace(worlds=1, device="cpu", motors=SimpleNamespace(nu=3))
    with pytest.raises(ValueError, match="finite"):
        BatchRunner(plant, [9], commands=np.full((1, 1, 3), 1.e50))


def test_resident_batch_does_not_substitute_t200_for_direct_forces():
    from tools.vehicle_worlds import setup_assemblies
    from uuv_mujoco.station_setup import Setup

    with pytest.raises(ValueError, match="T200"):
        setup_assemblies([Setup(direct_force_dt=.0005)], [9])
