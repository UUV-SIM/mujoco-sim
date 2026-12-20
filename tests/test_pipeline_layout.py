import pytest

from uuv_mujoco.subsea.scene import SceneConfig, build
from uuv_mujoco.subsea.survey import Survey


@pytest.mark.parametrize('seed', [0, 13, 29])
def test_short_course_preserves_fixture_sizes_and_reach(seed):
    model = build(SceneConfig(seed=seed, cad=False)).model
    assert model.body('valve_rotor').pos[0] == pytest.approx(14.7)
    assert model.site('mission_goal').pos[0] == Survey('pipeline').bins * .25 == 13.75
    for name, start, end, radius in [('pipe_main', -1.4, 15.02, .163), ('pipe_return', 7.101, 16.8, .13)]:
        pipe = model.geom(name)
        assert pipe.pos[0] - pipe.size[1] == pytest.approx(start)
        assert pipe.pos[0] + pipe.size[1] == pytest.approx(end)
        assert pipe.size[0] == radius
    for i in range(3):
        assert 0 < model.geom(f'defect_{i}').pos[0] < 13.75
    assert model.geom('valve_handle').size == pytest.approx([.014, .015, .092])
    assert Survey('farm').bins == 80
