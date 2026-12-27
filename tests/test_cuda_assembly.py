"""Production entry point checks for the resident assembled solver."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import pytest

from uuv_mujoco.station_setup import Setup


@pytest.mark.slow
@pytest.mark.parametrize('setup', [
    Setup('heavy', 'arm', 'off', False, 'pool'),
    Setup('scout', 'none', 'ping360', True, 'reef'),
    Setup('standard', 'gripper', 'echo', True, 'pipeline'),
])
def test_cuda_assembly_runner(setup):
    wp = pytest.importorskip('warp')
    if not wp.is_cuda_available():
        pytest.skip('Requires CUDA hardware')
    runner = Path(__file__).resolve().parents[1] / 'uuv_mujoco/run_uuv_mujoco.py'
    result = subprocess.run([
        sys.executable, str(runner), '--headless', '--steps', '24', '--unpaced',
        '--engine', 'newton-mujoco', '--device', 'cuda', '--profile', 'bluerov2_cad',
        '--station-loadout', json.dumps(asdict(setup)),
    ], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=240)
    assert result.returncode == 0, result.stdout[-4000:]
    assert 'CUDA ready device=cuda:' in result.stdout
    assert 'CUDA tick=4 graphs=2' in result.stdout


def test_first_assembly_tick_uses_trimmed_center_of_buoyancy():
    import numpy as np
    from uuv_mujoco.assembly_runtime import run_assembly

    def check(*, initial_setup, **_):
        model, data = initial_setup.model, initial_setup.data
        site = model.site('cob_site').id
        hull = initial_setup.base_id
        expected = data.xpos[hull] + data.xmat[hull].reshape(3, 3) @ model.site_pos[site]
        np.testing.assert_allclose(data.site_xpos[site], expected, atol=1e-10)

    setup = Setup('heavy', 'arm', 'off', False, 'pool')
    run_assembly(setup.scene_config(), check, engine='newton-mujoco')
