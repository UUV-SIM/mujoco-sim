"""End-to-end opt-in mission and replay through the shared CPU runner."""
from pathlib import Path

import pytest

from uuv_mujoco.subsea.mission_runtime import execute_common
from uuv_mujoco.subsea.record import Replay
from uuv_mujoco.subsea.scene import SceneConfig


@pytest.mark.slow
def test_scout_pipeline_common_runner_records_replay(tmp_path):
    cfg = SceneConfig(world='pipeline', vehicle='scout', tool='none',
                      fixture='survey', sonar=False, cad=False, hardware=False)
    target = tmp_path / 'survey'
    result = execute_common(cfg, target, engine='newton-mujoco')
    assert result['pass'] and result['goal_error_m'] < .25
    assert result['physics_dt_s'] == .0005 and result['thruster_hz'] == 100
    assert Replay(Path(target)).result['pass']
